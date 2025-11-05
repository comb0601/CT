"""
Fast Interactive Cone-Beam CT Simulator using PyQt5
Raw images overlaid on 2D projection widget

Installation:
pip install PyQt5 numpy pandas scipy matplotlib

Usage:
python ct_simulator_pyqt.py
"""

import sys
import os
import numpy as np
import pandas as pd
from scipy.optimize import least_squares

from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QSlider,
    QPushButton, QLabel, QCheckBox, QTableWidget, QTableWidgetItem,
    QGroupBox, QSpinBox, QFileDialog, QProgressDialog, QMessageBox,
    QTextEdit, QDialog, QDialogButtonBox
)
from PyQt5.QtCore import Qt, QTimer, pyqtSignal, QThread, QSize
from PyQt5.QtGui import QPainter, QColor, QPen, QBrush, QFont, QPixmap, QImage

import matplotlib
matplotlib.use('Qt5Agg')
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure


# --------------------------- Optimization Worker ---------------------------

class OptimizationThread(QThread):
    """Background thread for optimization to keep UI responsive"""
    progress = pyqtSignal(str)
    iteration_update = pyqtSignal(int, float)
    finished = pyqtSignal(np.ndarray, dict)

    def __init__(self, df, calib, initial_coords, fix_y=True):
        super().__init__()
        self.df = df
        self.calib = calib
        self.initial_coords = initial_coords
        self.fix_y = fix_y
        self.iteration_count = 0
        self.current_rms = 0

    def project_3d_to_2d(self, x, y, z, angle_rad, phantom_center_y):
        """Project 3D to 2D (pinhole) for given gantry angle and phantom center."""
        y_centered = y - phantom_center_y
        cos_a = np.cos(angle_rad)
        sin_a = np.sin(angle_rad)

        x_rot = x * cos_a - z * sin_a
        y_rot = y_centered
        z_rot = x * sin_a + z * cos_a

        source_z = -self.calib['mean_SOD']

        dx = x_rot
        dy = y_rot
        dz = z_rot - source_z

        t = self.calib['mean_SDD'] / dz

        u_mm = dx * t
        v_mm = dy * t

        u = u_mm / self.calib['pixel_pitch_x'] + self.calib['detector_width'] / 2 + self.calib['mean_detector_offsetX']
        v = -v_mm / self.calib['pixel_pitch_y'] + self.calib['detector_height'] / 2 + self.calib['mean_detector_offsetY']
        return u, v

    def compute_reprojection_error(self, coords_flat, phantom_center_y):
        """Compute reprojection errors with dynamic bead matching per frame."""
        num_beads = len(coords_flat) // 3
        coords_3d = coords_flat.reshape(num_beads, 3)
        residuals = []

        for frame_idx in self.df['frame_idx'].unique():
            frame_data = self.df[self.df['frame_idx'] == frame_idx]
            if len(frame_data) == 0:
                continue

            angle_rad = frame_data.iloc[0]['angle_rad']

            projected_beads = []
            for i in range(num_beads):
                proj_u, proj_v = self.project_3d_to_2d(
                    coords_3d[i, 0],
                    coords_3d[i, 1],
                    coords_3d[i, 2],
                    angle_rad,
                    phantom_center_y
                )
                projected_beads.append([proj_u, proj_v])

            projected_beads = np.array(projected_beads)
            detected_points = frame_data[['u', 'v']].values

            used_beads = set()
            for det_point in detected_points:
                min_dist = float('inf')
                best_bead_idx = None
                for i, proj_point in enumerate(projected_beads):
                    if i in used_beads:
                        continue
                    dist = np.hypot(proj_point[0] - det_point[0], proj_point[1] - det_point[1])
                    if dist < min_dist:
                        min_dist = dist
                        best_bead_idx = i

                if best_bead_idx is not None:
                    used_beads.add(best_bead_idx)
                    residuals.append(projected_beads[best_bead_idx, 0] - det_point[0])
                    residuals.append(projected_beads[best_bead_idx, 1] - det_point[1])

        self.iteration_count += 1
        if residuals:
            self.current_rms = float(np.sqrt(np.mean(np.array(residuals) ** 2)))
            if self.iteration_count % 10 == 0:
                self.iteration_update.emit(self.iteration_count, self.current_rms)

        return np.array(residuals)

    def run(self):
        """Run optimization"""
        try:
            self.progress.emit("Starting optimization...")

            num_beads = len(self.initial_coords)
            phantom_center_y = (self.initial_coords[:, 1].min() + self.initial_coords[:, 1].max()) / 2

            initial_error = self.compute_reprojection_error(self.initial_coords.flatten(), phantom_center_y)
            initial_rms = float(np.sqrt(np.mean(initial_error ** 2)))
            self.progress.emit(f"Initial RMS error: {initial_rms:.2f} pixels")

            if self.fix_y:
                self.progress.emit("Optimizing X,Z positions (Y fixed)...")
                fixed_y = self.initial_coords[:, 1].copy()
                x0 = self.initial_coords[:, [0, 2]].flatten()

                def error_func_fixed_y(xz_flat):
                    coords_3d = np.zeros((num_beads, 3))
                    xz_reshaped = xz_flat.reshape(num_beads, 2)
                    coords_3d[:, 0] = xz_reshaped[:, 0]
                    coords_3d[:, 1] = fixed_y
                    coords_3d[:, 2] = xz_reshaped[:, 1]
                    return self.compute_reprojection_error(coords_3d.flatten(), phantom_center_y)

                lower_bounds = [-50, -50] * num_beads
                upper_bounds = [50, 50] * num_beads

                result = least_squares(
                    error_func_fixed_y,
                    x0,
                    bounds=(lower_bounds, upper_bounds),
                    verbose=0,
                    ftol=1e-8,
                    xtol=1e-8,
                    max_nfev=1000
                )

                optimized_coords = np.zeros((num_beads, 3))
                xz_optimized = result.x.reshape(num_beads, 2)
                optimized_coords[:, 0] = xz_optimized[:, 0]
                optimized_coords[:, 1] = fixed_y
                optimized_coords[:, 2] = xz_optimized[:, 1]
            else:
                self.progress.emit("Optimizing X,Y,Z positions...")
                x0 = self.initial_coords.flatten()
                lower_bounds = [-50, 0, -50] * num_beads
                upper_bounds = [50, 50, 50] * num_beads

                result = least_squares(
                    lambda x: self.compute_reprojection_error(x, phantom_center_y),
                    x0,
                    bounds=(lower_bounds, upper_bounds),
                    verbose=0,
                    ftol=1e-8,
                    xtol=1e-8,
                    max_nfev=1000
                )
                optimized_coords = result.x.reshape(num_beads, 3)

            final_rms = float(np.sqrt(np.mean(result.fun ** 2)))
            self.progress.emit("Optimization completed!")
            self.progress.emit(f"Final RMS error: {final_rms:.2f} pixels")
            self.progress.emit(f"Improvement: {initial_rms - final_rms:.2f} pixels")

            stats = {
                'initial_rms': initial_rms,
                'final_rms': final_rms,
                'success': result.success,
                'message': result.message,
                'num_iterations': int(result.nfev)
            }
            self.finished.emit(optimized_coords, stats)

        except Exception as e:
            self.progress.emit(f"Error: {str(e)}")


# --------------------------- Progress Dialog ---------------------------

class OptimizationProgressDialog(QDialog):
    """Dialog showing optimization progress with live graph"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Optimization Progress")
        self.setMinimumSize(700, 500)
        self.setModal(True)

        layout = QVBoxLayout(self)

        self.status_label = QLabel("Starting optimization...")
        self.status_label.setFont(QFont('Arial', 12, QFont.Bold))
        self.status_label.setAlignment(Qt.AlignCenter)
        layout.addWidget(self.status_label)

        info_layout = QHBoxLayout()
        self.iteration_label = QLabel("Iteration: 0")
        self.iteration_label.setFont(QFont('Monospace', 10))
        self.rms_label = QLabel("RMS Error: --- px")
        self.rms_label.setFont(QFont('Monospace', 10))
        info_layout.addWidget(self.iteration_label)
        info_layout.addWidget(self.rms_label)
        info_layout.addStretch()
        layout.addLayout(info_layout)

        self.figure = Figure(figsize=(8, 5))
        self.canvas = FigureCanvas(self.figure)
        layout.addWidget(self.canvas)

        self.ax = self.figure.add_subplot(111)
        self.ax.set_xlabel('Iteration')
        self.ax.set_ylabel('RMS Error (pixels)')
        self.ax.set_title('Optimization Progress')
        self.ax.grid(True, alpha=0.3)

        self.iterations = []
        self.rms_errors = []

        layout.addWidget(QLabel("Log:"))
        self.log_text = QTextEdit()
        self.log_text.setReadOnly(True)
        self.log_text.setMaximumHeight(150)
        self.log_text.setFont(QFont('Monospace', 9))
        layout.addWidget(self.log_text)

        self.button_box = QDialogButtonBox(QDialogButtonBox.Close)
        self.button_box.button(QDialogButtonBox.Close).setEnabled(False)
        self.button_box.rejected.connect(self.reject)
        layout.addWidget(self.button_box)

    def add_log(self, message):
        self.log_text.append(message)
        self.log_text.verticalScrollBar().setValue(
            self.log_text.verticalScrollBar().maximum()
        )

    def update_iteration(self, iteration, rms_error):
        self.iterations.append(iteration)
        self.rms_errors.append(rms_error)

        self.iteration_label.setText(f"Iteration: {iteration}")
        self.rms_label.setText(f"RMS Error: {rms_error:.4f} px")

        self.ax.clear()
        self.ax.plot(self.iterations, self.rms_errors, 'b-', linewidth=2)
        self.ax.scatter(self.iterations[-1:], self.rms_errors[-1:], c='red', s=100, zorder=5)
        self.ax.set_xlabel('Iteration')
        self.ax.set_ylabel('RMS Error (pixels)')
        self.ax.set_title('Optimization Progress')
        self.ax.grid(True, alpha=0.3)

        if self.rms_errors:
            self.ax.text(
                0.02, 0.98,
                f'Current: {rms_error:.4f} px\nIteration: {iteration}',
                transform=self.ax.transAxes,
                va='top',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8)
            )

        self.canvas.draw()

    def optimization_finished(self):
        self.status_label.setText("✓ Optimization Complete!")
        self.status_label.setStyleSheet("color: green;")
        self.button_box.button(QDialogButtonBox.Close).setEnabled(True)


# --------------------------- Detector Widget ---------------------------

class DetectorWidget(QWidget):
    """Detector view widget with raw image overlay support"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.detector_width = 2500
        self.detector_height = 1200
        self.aspect_ratio = self.detector_width / self.detector_height

        self.setMinimumSize(int(600 * self.aspect_ratio), 600)

        self.projections = []
        self.trajectories = {}
        self.show_trajectories = False
        self.current_angle = 0

        # Raw image support
        self.raw_images = []           # file paths
        self.current_raw_pixmap = None
        self.show_raw_image = False
        self.raw_image_opacity = 0.7

        # Colors
        self.colors = []
        for i in range(10):
            hue = int((i * 36) % 360)
            self.colors.append(QColor.fromHsv(hue, 180, 200))

    def sizeHint(self):
        return QSize(int(600 * self.aspect_ratio), 600)

    def heightForWidth(self, width):
        return int(width / self.aspect_ratio)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        new_width = event.size().width()
        new_height = int(new_width / self.aspect_ratio)
        if new_height != event.size().height():
            self.setFixedHeight(new_height)

    def load_raw_images(self, folder_path):
        """Load raw images from a folder"""
        image_extensions = {'.tif', '.tiff', '.png', '.jpg', '.jpeg', '.bmp', '.raw'}
        image_files = []

        try:
            for filename in os.listdir(folder_path):
                ext = os.path.splitext(filename)[1].lower()
                if ext in image_extensions:
                    full_path = os.path.join(folder_path, filename)
                    if os.path.isfile(full_path):
                        image_files.append(full_path)
        except Exception as e:
            print(f"Error reading folder: {e}")
            return False

        if not image_files:
            return False

        image_files.sort(key=lambda x: os.path.basename(x))
        self.raw_images = image_files
        print(f"Loaded {len(image_files)} raw images")
        return True

    def set_raw_image_for_frame(self, frame_idx):
        if 0 <= frame_idx < len(self.raw_images):
            try:
                filepath = self.raw_images[frame_idx]
                if filepath.lower().endswith('.raw'):
                    raw_data = np.fromfile(filepath, dtype=np.uint16)
                    height = self.detector_height
                    width = self.detector_width
                    if len(raw_data) == width * height:
                        img_array = raw_data.reshape(height, width)
                    else:
                        total_pixels = len(raw_data)
                        possible_heights = [1200, 1024, 768, 600]
                        for h in possible_heights:
                            if total_pixels % h == 0:
                                w = total_pixels // h
                                img_array = raw_data.reshape(h, w)
                                break
                        else:
                            print(f"Cannot infer image dimensions from {len(raw_data)} pixels")
                            return False
                    img_min = int(img_array.min())
                    img_max = int(img_array.max())
                    if img_max > img_min:
                        img_normalized = ((img_array - img_min) / (img_max - img_min) * 255).astype(np.uint8)
                    else:
                        img_normalized = np.zeros_like(img_array, dtype=np.uint8)
                    h, w = img_normalized.shape
                    qimg = QImage(img_normalized.data, w, h, w, QImage.Format_Grayscale8)
                    pixmap = QPixmap.fromImage(qimg)
                else:
                    pixmap = QPixmap(filepath)

                if not pixmap.isNull():
                    self.current_raw_pixmap = pixmap
                    print(f"Loaded frame {frame_idx}: {os.path.basename(filepath)}")
                    self.update()
                    return True
                else:
                    print(f"Failed to load: {filepath}")
                    return False
            except Exception as e:
                print(f"Error loading image: {e}")
                import traceback
                traceback.print_exc()
                return False
        return False

    def set_projections(self, projections, angle, bead_display_size=16, xz_radius=None):
        self.projections = projections
        self.current_angle = angle
        self.bead_display_size = bead_display_size

        if self.show_trajectories:
            # Calculate trajectory length based on XZ plane size
            # Default to 360 if no radius provided, otherwise scale to ensure full circle
            max_trajectory_length = 360
            if xz_radius is not None and xz_radius > 0:
                # Scale trajectory length: larger radius needs more points for smooth circle
                # Use 10 points per mm of radius, minimum 360 for smooth animation
                max_trajectory_length = max(360, int(xz_radius * 10))
            
            for proj in projections:
                bead_id = proj['id'] - 1
                self.trajectories.setdefault(bead_id, []).append((proj['u'], proj['v']))
                if len(self.trajectories[bead_id]) > max_trajectory_length:
                    self.trajectories[bead_id].pop(0)

        self.update()

    def clear_trajectories(self):
        self.trajectories = {}
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)

        painter.fillRect(self.rect(), QColor(26, 26, 26))

        widget_aspect = self.width() / self.height()
        detector_aspect = self.detector_width / self.detector_height

        if widget_aspect > detector_aspect:
            display_height = self.height()
            display_width = int(display_height * detector_aspect)
            offset_x = (self.width() - display_width) // 2
            offset_y = 0
        else:
            display_width = self.width()
            display_height = int(display_width / detector_aspect)
            offset_x = 0
            offset_y = (self.height() - display_height) // 2

        scale_x = display_width / self.detector_width
        scale_y = display_height / self.detector_height

        painter.save()
        painter.translate(offset_x, offset_y)

        if self.show_raw_image and self.current_raw_pixmap is not None:
            painter.setOpacity(self.raw_image_opacity)
            scaled_pixmap = self.current_raw_pixmap.scaled(
                display_width, display_height, Qt.IgnoreAspectRatio, Qt.SmoothTransformation
            )
            painter.drawPixmap(0, 0, scaled_pixmap)
            painter.setOpacity(1.0)

        painter.setPen(QPen(QColor(51, 51, 51), 1))
        for i in range(11):
            x = int(i * display_width / 10)
            y = int(i * display_height / 10)
            painter.drawLine(x, 0, x, display_height)
            painter.drawLine(0, y, display_width, y)

        painter.setPen(QPen(QColor(102, 102, 102), 1, Qt.DashLine))
        cx = display_width // 2
        cy = display_height // 2
        painter.drawLine(cx - 20, cy, cx + 20, cy)
        painter.drawLine(cx, cy - 20, cx, cy + 20)

        painter.setFont(QFont('Arial', 10, QFont.Bold))
        bead_radius = self.bead_display_size // 2

        # Trajectories
        if self.show_trajectories:
            for bead_id, traj in self.trajectories.items():
                if len(traj) < 2:
                    continue
                color = QColor(self.colors[bead_id])
                color.setAlpha(80)
                painter.setPen(QPen(color, 2))
                for i in range(len(traj) - 1):
                    x1 = int(traj[i][0] * scale_x)
                    y1 = int(traj[i][1] * scale_y)
                    x2 = int(traj[i + 1][0] * scale_x)
                    y2 = int(traj[i + 1][1] * scale_y)
                    painter.drawLine(x1, y1, x2, y2)

        # Beads
        for proj in self.projections:
            x = int(proj['u'] * scale_x)
            y = int(proj['v'] * scale_y)
            bead_id = proj['id'] - 1
            in_bounds = proj['in_bounds']

            color = QColor(self.colors[bead_id])
            if not in_bounds:
                color.setAlpha(80)

            painter.setBrush(QBrush(color))
            edge_color = QColor(255, 255, 255) if in_bounds else QColor(255, 0, 0)
            painter.setPen(QPen(edge_color, 2))
            painter.drawEllipse(x - bead_radius, y - bead_radius, self.bead_display_size, self.bead_display_size)

            painter.setPen(QPen(QColor(255, 255, 255) if in_bounds else QColor(255, 136, 136)))
            painter.drawText(x + bead_radius + 4, y + 5, str(proj['id']))

        painter.restore()

        painter.setPen(QPen(QColor(255, 255, 255)))
        painter.setFont(QFont('Monospace', 12))
        painter.drawText(self.width() - 180, 30, f"Angle: {self.current_angle:.1f}°")


# --------------------------- Main App ---------------------------

class CTSimulator(QMainWindow):
    def __init__(self):
        super().__init__()

        # Calibration
        self.calib = {
            'rotation_dir': 'CCW',
            'angular_range': 360.112,
            'mean_SOD': 277.427,
            'mean_SDD': 860.849,
            'mean_detector_offsetX': 36.5165,
            'mean_detector_offsetY': 0,
            'detector_width': 2500,
            'detector_height': 1200,
            'pixel_pitch_x': 0.095,
            'pixel_pitch_y': 0.095,
        }

        # 3D beads
        self.beads_3d = np.array([
            [-6.58857, 12.0, -7.85196],
            [2.652895, 12.0, 9.90074],
            [-2.6529, 13.9, 9.90074],
            [9.631849, 20.6, 3.505706],
            [7.247845, 23.4, -7.24784],
            [-9.28965, 28.6, 4.331837],
            [9.631849, 29.1, 3.505706],
            [-2.6529, 34.6, 9.90074],
            [-6.58857, 37.7, -7.85196],
            [2.652895, 37.7, 9.90074]
        ])
        self.phantom_center_y = (self.beads_3d[:, 1].min() + self.beads_3d[:, 1].max()) / 2

        # State
        self.current_angle = 0.0
        self.current_raw_angle = 0.0
        self.is_playing = False
        self.animation_speed = 50
        self.loaded_detections = None
        self.bead_display_size = 16
        self.phantom_scale = 1.0
        self.y_shift = 0.0

        # Sync state
        self.sync_to_raw = False
        self.angle_offset_deg = 0.0  # phantom = measured_angle + offset

        # Timer
        self.timer = QTimer()
        self.timer.timeout.connect(self.animate_step)

        self.coord_table = None
        self.init_ui()
        self.update_projections()

    # ---------------- UI setup ----------------

    def init_ui(self):
        self.setWindowTitle('Interactive Cone-Beam CT Simulator')
        self.setGeometry(100, 100, 1600, 900)

        menubar = self.menuBar()
        
        # Add toolbar buttons directly to menubar
        load_raw_btn = QPushButton("📂 Load Raw Images")
        load_raw_btn.setStyleSheet("""
            QPushButton {
                background-color: #0e639c; color: white; border: none; border-radius: 4px;
                padding: 6px 12px; font-weight: bold; margin: 2px;
            }
            QPushButton:hover { background-color: #1177bb; }
            QPushButton:pressed { background-color: #0d5689; }
        """)
        load_raw_btn.clicked.connect(self.load_raw_images)
        
        export_btn = QPushButton("💾 Export 3D Coordinates")
        export_btn.setStyleSheet("""
            QPushButton {
                background-color: #0e639c; color: white; border: none; border-radius: 4px;
                padding: 6px 12px; font-weight: bold; margin: 2px;
            }
            QPushButton:hover { background-color: #1177bb; }
            QPushButton:pressed { background-color: #0d5689; }
        """)
        export_btn.clicked.connect(self.export_3d_coordinates)
        
        # Create a widget to hold the buttons
        toolbar_widget = QWidget()
        toolbar_layout = QHBoxLayout(toolbar_widget)
        toolbar_layout.setContentsMargins(5, 2, 5, 2)
        toolbar_layout.setSpacing(5)
        toolbar_layout.addWidget(load_raw_btn)
        toolbar_layout.addWidget(export_btn)
        toolbar_layout.addStretch()
        
        menubar.setCornerWidget(toolbar_widget, Qt.TopLeftCorner)

        # Central
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QHBoxLayout(central_widget)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(0)

        left_panel = self.create_left_panel()
        left_panel.setMaximumWidth(400)
        right_panel = self.create_right_panel()

        main_layout.addWidget(left_panel)
        main_layout.addWidget(right_panel)

    def create_left_panel(self):
        panel = QWidget()
        panel.setStyleSheet("""
            QWidget { background-color: #1e1e1e; }
            QGroupBox {
                color: #ffffff; border: 1px solid #3c3c3c; border-radius: 6px;
                margin-top: 12px; padding-top: 16px; font-weight: bold;
            }
            QGroupBox::title { subcontrol-origin: margin; left: 12px; padding: 0 8px; }
            QPushButton {
                background-color: #0e639c; color: white; border: none; border-radius: 4px;
                padding: 8px; font-weight: bold;
            }
            QPushButton:hover { background-color: #1177bb; }
            QPushButton:pressed { background-color: #0d5689; }
            QLabel, QCheckBox { color: #cccccc; }
        """)
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(8)

        # Rotation
        rotation_group = QGroupBox("Rotation Control")
        rotation_layout = QVBoxLayout(rotation_group)

        self.play_button = QPushButton("▶ Play")
        self.play_button.clicked.connect(self.toggle_play)
        rotation_layout.addWidget(self.play_button)

        reset_button = QPushButton("↻ Reset")
        reset_button.clicked.connect(self.reset_angle)
        rotation_layout.addWidget(reset_button)

        phantom_label = QLabel("Phantom Angle:")
        phantom_label.setFont(QFont('Arial', 10, QFont.Bold))
        rotation_layout.addWidget(phantom_label)

        angle_layout = QHBoxLayout()
        angle_layout.addWidget(QLabel("Angle:"))
        self.angle_label = QLabel("0.0°")
        self.angle_label.setMinimumWidth(60)
        angle_layout.addWidget(self.angle_label)
        rotation_layout.addLayout(angle_layout)

        self.angle_slider = QSlider(Qt.Horizontal)
        self.angle_slider.setMinimum(0)
        self.angle_slider.setMaximum(3600)
        self.angle_slider.setValue(0)
        self.angle_slider.valueChanged.connect(self.on_angle_change)
        rotation_layout.addWidget(self.angle_slider)

        raw_angle_label = QLabel("Raw Image Angle:")
        raw_angle_label.setFont(QFont('Arial', 10, QFont.Bold))
        rotation_layout.addWidget(raw_angle_label)

        raw_angle_display = QHBoxLayout()
        raw_angle_display.addWidget(QLabel("Angle:"))
        self.raw_angle_label = QLabel("0.0°")
        self.raw_angle_label.setMinimumWidth(60)
        raw_angle_display.addWidget(self.raw_angle_label)
        rotation_layout.addLayout(raw_angle_display)

        self.raw_angle_slider = QSlider(Qt.Horizontal)
        self.raw_angle_slider.setMinimum(0)
        self.raw_angle_slider.setMaximum(3600)
        self.raw_angle_slider.setValue(0)
        self.raw_angle_slider.setEnabled(False)
        self.raw_angle_slider.valueChanged.connect(self.on_raw_angle_change)
        rotation_layout.addWidget(self.raw_angle_slider)

        speed_layout = QHBoxLayout()
        speed_layout.addWidget(QLabel("Speed:"))
        self.speed_spin = QSpinBox()
        self.speed_spin.setMinimum(10)
        self.speed_spin.setMaximum(200)
        self.speed_spin.setValue(50)
        self.speed_spin.setSuffix(" ms/frame")
        self.speed_spin.valueChanged.connect(self.on_speed_change)
        speed_layout.addWidget(self.speed_spin)
        rotation_layout.addLayout(speed_layout)

        self.traj_checkbox = QCheckBox("Show Trajectories")
        self.traj_checkbox.stateChanged.connect(self.on_trajectory_toggle)
        rotation_layout.addWidget(self.traj_checkbox)

        layout.addWidget(rotation_group)

        # Display
        display_group = QGroupBox("Display Settings")
        display_layout = QVBoxLayout(display_group)

        bead_size_layout = QHBoxLayout()
        bead_size_layout.addWidget(QLabel("Bead Display Size:"))
        self.bead_size_spin = QSpinBox()
        self.bead_size_spin.setMinimum(4)
        self.bead_size_spin.setMaximum(50)
        self.bead_size_spin.setValue(16)
        self.bead_size_spin.setSuffix(" px")
        self.bead_size_spin.valueChanged.connect(self.on_bead_size_change)
        bead_size_layout.addWidget(self.bead_size_spin)
        display_layout.addLayout(bead_size_layout)

        scale_label = QLabel("Phantom Scale (XZ):")
        scale_label.setFont(QFont('Arial', 10, QFont.Bold))
        display_layout.addWidget(scale_label)

        scale_control = QHBoxLayout()
        scale_control.addWidget(QLabel("Scale:"))
        self.scale_label = QLabel("1.00x")
        self.scale_label.setMinimumWidth(60)
        scale_control.addWidget(self.scale_label)
        display_layout.addLayout(scale_control)

        self.scale_slider = QSlider(Qt.Horizontal)
        self.scale_slider.setMinimum(50)
        self.scale_slider.setMaximum(200)
        self.scale_slider.setValue(100)
        self.scale_slider.valueChanged.connect(self.on_scale_change)
        display_layout.addWidget(self.scale_slider)

        reset_scale_btn = QPushButton("Reset Scale")
        reset_scale_btn.clicked.connect(self.reset_scale)
        display_layout.addWidget(reset_scale_btn)

        yshift_label = QLabel("Y-Axis Shift:")
        yshift_label.setFont(QFont('Arial', 10, QFont.Bold))
        display_layout.addWidget(yshift_label)

        yshift_control = QHBoxLayout()
        yshift_control.addWidget(QLabel("Shift:"))
        self.yshift_label = QLabel("0.0 mm")
        self.yshift_label.setMinimumWidth(60)
        yshift_control.addWidget(self.yshift_label)
        display_layout.addLayout(yshift_control)

        self.yshift_slider = QSlider(Qt.Horizontal)
        self.yshift_slider.setMinimum(-500)
        self.yshift_slider.setMaximum(500)
        self.yshift_slider.setValue(0)
        self.yshift_slider.valueChanged.connect(self.on_yshift_change)
        display_layout.addWidget(self.yshift_slider)

        reset_yshift_btn = QPushButton("Reset Y-Shift")
        reset_yshift_btn.clicked.connect(self.reset_yshift)
        display_layout.addWidget(reset_yshift_btn)

        layout.addWidget(display_group)

        # Raw overlay controls
        overlay_group = QGroupBox("Raw Image Overlay")
        overlay_layout = QVBoxLayout(overlay_group)

        self.raw_status_label = QLabel("No raw images loaded")
        self.raw_status_label.setStyleSheet("color: gray; font-style: italic;")
        overlay_layout.addWidget(self.raw_status_label)

        self.show_raw_checkbox = QCheckBox("Show Raw Image")
        self.show_raw_checkbox.setEnabled(False)
        self.show_raw_checkbox.stateChanged.connect(self.on_show_raw_toggle)
        overlay_layout.addWidget(self.show_raw_checkbox)

        opacity_layout = QHBoxLayout()
        opacity_layout.addWidget(QLabel("Opacity:"))
        self.opacity_slider = QSlider(Qt.Horizontal)
        self.opacity_slider.setMinimum(0)
        self.opacity_slider.setMaximum(100)
        self.opacity_slider.setValue(70)
        self.opacity_slider.setEnabled(False)
        self.opacity_slider.valueChanged.connect(self.on_opacity_change)
        opacity_layout.addWidget(self.opacity_slider)
        self.opacity_label = QLabel("70%")
        self.opacity_label.setMinimumWidth(40)
        opacity_layout.addWidget(self.opacity_label)
        overlay_layout.addLayout(opacity_layout)

        layout.addWidget(overlay_group)
        layout.addStretch()
        return panel

    def create_right_panel(self):
        panel = QWidget()
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        self.detector_widget = DetectorWidget()
        layout.addWidget(self.detector_widget)
        return panel

    # ---------------- Raw images & detections ----------------

    def load_raw_images(self):
        folder = QFileDialog.getExistingDirectory(self, "Select Raw Images Folder")
        if not folder:
            return

        progress = QProgressDialog("Loading raw images...", None, 0, 100, self)
        progress.setWindowModality(Qt.WindowModal)
        progress.setMinimumDuration(0)
        progress.setValue(10)
        QApplication.processEvents()

        success = self.detector_widget.load_raw_images(folder)
        progress.setValue(50)
        QApplication.processEvents()

        if success:
            num_images = len(self.detector_widget.raw_images)
            self.raw_status_label.setText(f"✓ Loaded {num_images} images")
            self.raw_status_label.setStyleSheet("color: green;")
            self.show_raw_checkbox.setEnabled(True)
            self.opacity_slider.setEnabled(True)
            self.raw_angle_slider.setEnabled(True)

            progress.setValue(80)
            QApplication.processEvents()

            ok = self.detector_widget.set_raw_image_for_frame(0)
            progress.setValue(100)
            progress.close()

            if ok:
                self.show_raw_checkbox.setChecked(True)
                QMessageBox.information(
                    self, "Images Loaded",
                    f"Successfully loaded {num_images} raw images.\n\nRaw image overlay is now enabled."
                )
            else:
                QMessageBox.warning(
                    self, "Display Error",
                    f"Loaded {num_images} images but failed to display the first image."
                )
        else:
            progress.setValue(100)
            progress.close()
            QMessageBox.warning(
                self, "No Images Found",
                f"No image files found in:\n{folder}\n\nSupported: TIF, TIFF, PNG, JPG, JPEG, BMP, RAW"
            )

    def load_detections(self):
        filename, _ = QFileDialog.getOpenFileName(self, "Load Detection CSV", "", "CSV Files (*.csv)")
        if filename:
            try:
                df = pd.read_csv(filename)
                required = ['frame_idx', 'angle_rad', 'bead_id', 'u', 'v']
                missing = [c for c in required if c not in df.columns]
                if missing:
                    QMessageBox.warning(self, "Invalid CSV", f"Missing required columns: {', '.join(missing)}")
                    return

                self.loaded_detections = df
                num_frames = len(df['frame_idx'].unique())
                num_beads = len(df['bead_id'].unique())
                num_detections = len(df)

                QMessageBox.information(
                    self, "Detections Loaded",
                    f"Loaded {num_detections} detections\n"
                    f"{num_beads} beads × {num_frames} frames\n\n"
                    f"You can now run optimization from File → Export 3D Coordinates (after Optimize)."
                )
            except Exception as e:
                QMessageBox.critical(self, "Error Loading CSV", f"Failed to load CSV file:\n{str(e)}")

    # ---------------- Projections & geometry ----------------

    def project_3d_to_2d(self, x, y, z, angle_rad):
        x_scaled = x * self.phantom_scale
        z_scaled = z * self.phantom_scale
        y_shifted = y + self.y_shift
        y_centered = y_shifted - self.phantom_center_y

        cos_a = np.cos(angle_rad)
        sin_a = np.sin(angle_rad)

        x_rot = x_scaled * cos_a - z_scaled * sin_a
        y_rot = y_centered
        z_rot = x_scaled * sin_a + z_scaled * cos_a

        source_z = -self.calib['mean_SOD']
        dx, dy, dz = x_rot, y_rot, z_rot - source_z
        t = self.calib['mean_SDD'] / dz

        u_mm = dx * t
        v_mm = dy * t

        u = u_mm / self.calib['pixel_pitch_x'] + self.calib['detector_width'] / 2 + self.calib['mean_detector_offsetX']
        v = -v_mm / self.calib['pixel_pitch_y'] + self.calib['detector_height'] / 2 + self.calib['mean_detector_offsetY']
        return u, v

    def get_projections(self, angle_deg):
        angle_rad = np.radians(angle_deg)
        projections = []
        for i, bead in enumerate(self.beads_3d):
            u, v = self.project_3d_to_2d(bead[0], bead[1], bead[2], angle_rad)
            projections.append({
                'id': i + 1,
                'x': bead[0], 'y': bead[1], 'z': bead[2],
                'u': u, 'v': v,
                'in_bounds': 0 <= u <= self.calib['detector_width'] and 0 <= v <= self.calib['detector_height']
            })
        return projections

    def update_projections(self):
        # If locked, drive phantom angle from raw images (or detections) + offset
        if self.sync_to_raw:
            if len(self.detector_widget.raw_images) > 0:
                frame_idx = int((self.current_raw_angle / 360.0) * len(self.detector_widget.raw_images))
                frame_idx = min(frame_idx, len(self.detector_widget.raw_images) - 1)
            else:
                frame_idx = 0

            det_angle_deg = None
            if self.loaded_detections is not None and 'frame_idx' in self.loaded_detections.columns:
                det = self.loaded_detections[self.loaded_detections['frame_idx'] == frame_idx]
                if len(det) > 0 and 'angle_rad' in det.columns:
                    det_angle_deg = float(np.degrees(det.iloc[0]['angle_rad']))

            if det_angle_deg is None:
                det_angle_deg = self.current_raw_angle  # fallback uniform

            self.current_angle = (det_angle_deg + self.angle_offset_deg) % 360.0
            self.angle_slider.blockSignals(True)
            self.angle_slider.setValue(int(self.current_angle * 10))
            self.angle_slider.blockSignals(False)

        projections = self.get_projections(self.current_angle)
        
        # Calculate XZ plane radius for trajectory length calculation
        xz_coords = self.beads_3d[:, [0, 2]] * self.phantom_scale
        xz_radius = float(np.max(np.sqrt(np.sum(xz_coords**2, axis=1))))
        
        self.detector_widget.set_projections(projections, self.current_angle, self.bead_display_size, xz_radius)

        # Update raw image
        if len(self.detector_widget.raw_images) > 0:
            frame_idx = int((self.current_raw_angle / 360.0) * len(self.detector_widget.raw_images))
            frame_idx = min(frame_idx, len(self.detector_widget.raw_images) - 1)
            self.detector_widget.set_raw_image_for_frame(frame_idx)

        self.angle_label.setText(f"{self.current_angle:.1f}°")
        self.raw_angle_label.setText(f"{self.current_raw_angle:.1f}°")

    # ---------------- Controls ----------------

    def on_bead_size_change(self, value):
        self.bead_display_size = value
        self.update_projections()

    def on_scale_change(self, value):
        self.phantom_scale = value / 100.0
        self.scale_label.setText(f"{self.phantom_scale:.2f}x")
        self.update_projections()

    def reset_scale(self):
        self.phantom_scale = 1.0
        self.scale_slider.setValue(100)
        self.scale_label.setText("1.00x")
        self.update_projections()

    def on_yshift_change(self, value):
        self.y_shift = value / 10.0
        self.yshift_label.setText(f"{self.y_shift:.1f} mm")
        self.update_projections()

    def reset_yshift(self):
        self.y_shift = 0.0
        self.yshift_slider.setValue(0)
        self.yshift_label.setText("0.0 mm")
        self.update_projections()

    def on_angle_change(self, value):
        self.current_angle = value / 10.0
        self.update_projections()

    def on_raw_angle_change(self, value):
        self.current_raw_angle = value / 10.0
        self.update_projections()

    def on_speed_change(self, value):
        self.animation_speed = value
        if self.is_playing:
            self.timer.setInterval(self.animation_speed)

    def on_trajectory_toggle(self, state):
        self.detector_widget.show_trajectories = (state == Qt.Checked)
        if not self.detector_widget.show_trajectories:
            self.detector_widget.clear_trajectories()
        self.detector_widget.update()

    def toggle_play(self):
        self.is_playing = not self.is_playing
        if self.is_playing:
            self.play_button.setText("⏸ Pause")
            self.timer.start(self.animation_speed)
        else:
            self.play_button.setText("▶ Play")
            self.timer.stop()

    def animate_step(self):
        self.current_angle = (self.current_angle + 1.0) % 360.0
        self.current_raw_angle = (self.current_raw_angle + 1.0) % 360.0
        self.angle_slider.setValue(int(self.current_angle * 10))
        self.raw_angle_slider.setValue(int(self.current_raw_angle * 10))

    def reset_angle(self):
        self.current_angle = 0.0
        self.current_raw_angle = 0.0
        self.angle_slider.setValue(0)
        self.raw_angle_slider.setValue(0)
        self.detector_widget.clear_trajectories()
        self.update_projections()

    # Raw overlay toggles
    def on_show_raw_toggle(self, state):
        is_checked = (state == Qt.Checked)
        self.detector_widget.show_raw_image = is_checked
        self.detector_widget.update()

    def on_opacity_change(self, value):
        self.detector_widget.raw_image_opacity = value / 100.0
        self.opacity_label.setText(f"{value}%")
        self.detector_widget.update()

    # ---------------- Export & Optimize ----------------

    def export_3d_coordinates(self):
        filename, _ = QFileDialog.getSaveFileName(
            self, "Export 3D Bead Coordinates", "bead_coordinates_3d.csv", "CSV Files (*.csv)"
        )
        if not filename:
            return

        try:
            # Get current phantom angle in radians
            current_angle_rad = np.radians(self.current_angle)
            cos_a = np.cos(current_angle_rad)
            sin_a = np.sin(current_angle_rad)
            
            data = []
            for i, bead in enumerate(self.beads_3d):
                # Calculate x_scaled, y_centered, z_scaled as used in projection
                x_scaled = bead[0] * self.phantom_scale
                z_scaled = bead[2] * self.phantom_scale
                y_shifted = bead[1] + self.y_shift
                y_centered = y_shifted - self.phantom_center_y

                # Apply rotation with current phantom angle
                x_rot = x_scaled * cos_a - z_scaled * sin_a
                y_rot = y_centered
                z_rot = x_scaled * sin_a + z_scaled * cos_a

                data.append({
                    'bead_id': i + 1, 
                    'x_rot': x_rot, 
                    'y_rot': y_rot, 
                    'z_rot': z_rot
                })

            df = pd.DataFrame(data)

            with open(filename, 'w') as f:
                f.write("# 3D Bead Coordinates Export (Rotated to Current Phantom Angle)\n")
                f.write(f"# Generated: {pd.Timestamp.now()}\n")
                f.write(f"# Applied Parameters: Scale(XZ)={self.phantom_scale:.3f}x, Y-Shift={self.y_shift:.1f}mm\n")
                f.write(f"# Phantom Center Y: {self.phantom_center_y:.4f} mm\n")
                f.write(f"# Phantom Angle: {self.current_angle:.1f}° (rotation applied)\n")
                f.write("# Coordinates are rotated and ready for projection (no further rotation needed)\n")
                f.write("# \n")
                df.to_csv(f, index=False)

            QMessageBox.information(self, "Export Complete", f"Saved to:\n{filename}")

        except Exception as e:
            QMessageBox.critical(self, "Export Error", f"Failed to export coordinates:\n{str(e)}")

    def run_optimization(self):
        if self.loaded_detections is None:
            QMessageBox.warning(self, "No Detections", "Please load a detection CSV file first.")
            return

        reply = QMessageBox.information(
            self, "Dynamic Bead Matching",
            "Optimization matches beads per frame by nearest projected position.\n"
            "This handles reorderings during rotation.\n\nContinue?",
            QMessageBox.Ok | QMessageBox.Cancel
        )
        if reply != QMessageBox.Ok:
            return

        progress_dialog = OptimizationProgressDialog(self)

        def on_optimization_finished(optimized_coords, stats):
            progress_dialog.optimization_finished()

            # Update state
            self.beads_3d = optimized_coords
            self.phantom_center_y = (optimized_coords[:, 1].min() + optimized_coords[:, 1].max()) / 2
            self.update_projections()

            # Show results to log
            result_text = f"""
Optimization Results:
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Initial RMS Error:  {stats['initial_rms']:.4f} pixels
Final RMS Error:    {stats['final_rms']:.4f} pixels
Improvement:        {stats['initial_rms'] - stats['final_rms']:.4f} pixels

Success: {stats['success']}
Iterations: {stats['num_iterations']}

Optimized 3D Coordinates:
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"""
            for i, coord in enumerate(optimized_coords):
                result_text += f"\nBead {i+1}: ({coord[0]:8.4f}, {coord[1]:8.4f}, {coord[2]:8.4f}) mm"
            progress_dialog.add_log("\n" + result_text)

            # Offer to save
            reply2 = QMessageBox.question(
                self, "Save Optimized Coordinates",
                "Would you like to save the optimized 3D coordinates?",
                QMessageBox.Yes | QMessageBox.No
            )
            if reply2 == QMessageBox.Yes:
                filename, _ = QFileDialog.getSaveFileName(
                    self, "Save Optimized Coordinates", "optimized_3d_coordinates.csv", "CSV Files (*.csv)"
                )
                if filename:
                    df = pd.DataFrame(optimized_coords, columns=['x_mm', 'y_mm', 'z_mm'])
                    df.insert(0, 'bead_id', np.arange(1, len(optimized_coords) + 1))
                    df.to_csv(filename, index=False)
                    QMessageBox.information(self, "Saved", f"Saved to:\n{filename}")

        # Start worker
        fix_y = True  # default; you can add a UI toggle if desired
        self.optim_thread = OptimizationThread(
            self.loaded_detections,
            self.calib,
            self.beads_3d.copy(),
            fix_y
        )
        self.optim_thread.progress.connect(progress_dialog.add_log)
        self.optim_thread.iteration_update.connect(progress_dialog.update_iteration)
        self.optim_thread.finished.connect(on_optimization_finished)
        self.optim_thread.start()

        progress_dialog.show()

    # --------------- Entry points ---------------


def main():
    app = QApplication(sys.argv)

    # Dark theme
    app.setStyle('Fusion')
    palette = app.palette()
    palette.setColor(palette.Window, QColor(30, 30, 30))
    palette.setColor(palette.WindowText, QColor(204, 204, 204))
    palette.setColor(palette.Base, QColor(37, 37, 38))
    palette.setColor(palette.AlternateBase, QColor(45, 45, 48))
    palette.setColor(palette.ToolTipBase, QColor(50, 50, 50))
    palette.setColor(palette.ToolTipText, QColor(204, 204, 204))
    palette.setColor(palette.Text, QColor(204, 204, 204))
    palette.setColor(palette.Button, QColor(60, 60, 60))
    palette.setColor(palette.ButtonText, QColor(204, 204, 204))
    palette.setColor(palette.BrightText, Qt.white)
    palette.setColor(palette.Link, QColor(14, 99, 156))
    palette.setColor(palette.Highlight, QColor(9, 71, 113))
    palette.setColor(palette.HighlightedText, Qt.white)
    app.setPalette(palette)

    app.setFont(QFont("Segoe UI", 9))

    sim = CTSimulator()
    sim.show()
    sys.exit(app.exec_())


if __name__ == '__main__':
    main()