import sys
import os
import cv2
from PySide6.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout, 
                               QHBoxLayout, QPushButton, QLabel, QFileDialog, 
                               QListWidget, QListWidgetItem, QProgressBar, 
                               QMessageBox, QGroupBox, QDialog, QSlider)
from PySide6.QtCore import Qt, QThread, Signal, QSize, QProcess
from PySide6.QtGui import QImage, QPixmap, QFont

# Import from existing modules
try:
    from bodyui import PoseAnalyzer, ExportWorker
except ImportError as e:
    print(f"Error importing modules: {e}")
    sys.exit(1)

class BatchBodyWorker(QThread):
    progress = Signal(int)
    finished = Signal(bool, str)
    frame_ready = Signal(object)
    
    def __init__(self, video_path, output_dir):
        super().__init__()
        self.video_path = video_path
        self.output_dir = output_dir
        
    def run(self):
        try:
            analyzer = PoseAnalyzer()
            if not analyzer.load_video(self.video_path):
                self.finished.emit(False, "Failed to load video")
                return
                
            total_frames = analyzer.total_frames
            width = analyzer.width
            height = analyzer.height
            fps = analyzer.fps
            
            # Setup Video Writer
            os.makedirs(self.output_dir, exist_ok=True)
            video_out_path = os.path.join(self.output_dir, "pose_video.mp4")
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            out = cv2.VideoWriter(video_out_path, fourcc, fps, (width, height))
            
            current_frame = 0
            
            while True:
                success, display_frame, plot_img, bilateral_img, metrics, dominance = analyzer.process_next_frame()
                if not success:
                    break
                
                if display_frame is not None:
                    out.write(display_frame)
                    
                    # Prepare rich data package for UI
                    data = {
                        'video': self.convert_frame(display_frame),
                        'graph': self.convert_frame(plot_img) if plot_img is not None else None,
                        'bilateral': self.convert_frame(bilateral_img) if bilateral_img is not None else None,
                        'metrics': metrics,
                        'dominance': dominance
                    }
                    self.frame_ready.emit(data)
                
                current_frame += 1
                if total_frames > 0 and current_frame % 10 == 0:
                    self.progress.emit(int((current_frame / total_frames) * 100))
            
            out.release()
            
            # Export data using ExportWorker to generate all graphs and reports
            export_options = {
                'selected_joints': analyzer.get_joint_names(),
                'export_csv': True,
                'include_angles': True,
                'include_velocities': True,
                'include_rom': True,
                'include_dominance': True,
                'export_graphs': True,
                'export_symmetry': True,
                'export_summary': True
            }
            
            # Run ExportWorker synchronously to generate all artifacts
            exporter = ExportWorker(analyzer.frame_data, export_options, self.output_dir, analyzer)
            exporter.run()
                
            self.finished.emit(True, "Analysis complete")
            
        except Exception as e:
            self.finished.emit(False, str(e))
            
    def convert_frame(self, frame):
        rgb_image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb_image.shape
        bytes_per_line = ch * w
        return QImage(rgb_image.data, w, h, bytes_per_line, QImage.Format_RGB888).copy()

class ROISetter(QDialog):
    pass # Removed as we use full UI now

class SequenceManager(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("DeepWeight Sequence Manager")
        self.resize(900, 700)
        
        central = QWidget()
        self.setCentralWidget(central)
        layout = QVBoxLayout(central)
        
        # Directory Selection
        dir_layout = QHBoxLayout()
        self.dir_label = QLabel("No directory selected")
        self.btn_dir = QPushButton("Select Video Directory")
        self.btn_dir.clicked.connect(self.select_directory)
        dir_layout.addWidget(self.dir_label)
        dir_layout.addWidget(self.btn_dir)
        layout.addLayout(dir_layout)
        
        # Video List
        self.video_list = QListWidget()
        layout.addWidget(self.video_list)
        
        # Controls
        controls_group = QGroupBox("Batch Operations")
        controls_layout = QVBoxLayout()
        
        # Step 1: Body Analysis
        step1_layout = QHBoxLayout()
        self.btn_body = QPushButton("1. Run Body Analysis (Auto)")
        self.btn_body.clicked.connect(self.run_body_analysis)
        self.btn_body.setEnabled(False)
        self.prog_body = QProgressBar()
        step1_layout.addWidget(self.btn_body)
        step1_layout.addWidget(self.prog_body)
        controls_layout.addLayout(step1_layout)
        
        # Step 2: Barbell Analysis (Interactive)
        step2_layout = QHBoxLayout()
        self.btn_barbell = QPushButton("2. Run Barbell Analysis (Interactive)")
        self.btn_barbell.clicked.connect(self.run_barbell_interactive)
        self.btn_barbell.setEnabled(False)
        step2_layout.addWidget(self.btn_barbell)
        controls_layout.addLayout(step2_layout)
        
        controls_group.setLayout(controls_layout)
        layout.addWidget(controls_group)
        
        # Live Preview
        preview_group = QGroupBox("Live Analysis Preview")
        preview_layout = QHBoxLayout()
        
        # Video Area
        self.preview_label = QLabel("Waiting for video...")
        self.preview_label.setAlignment(Qt.AlignCenter)
        self.preview_label.setMinimumSize(480, 360)
        self.preview_label.setStyleSheet("background-color: #000; color: #666;")
        preview_layout.addWidget(self.preview_label, 2)
        
        # Stats Area
        stats_panel = QWidget()
        stats_layout = QVBoxLayout(stats_panel)
        stats_layout.setContentsMargins(0, 0, 0, 0)
        
        self.metrics_label = QLabel("Metrics will appear here")
        self.metrics_label.setStyleSheet("background-color: #222; color: #eee; padding: 5px; font-family: Consolas;")
        self.metrics_label.setAlignment(Qt.AlignTop | Qt.AlignLeft)
        self.metrics_label.setFont(QFont("Consolas", 9))
        stats_layout.addWidget(self.metrics_label, 1)
        
        self.graph_label = QLabel("Graph")
        self.graph_label.setStyleSheet("background-color: #111; color: #444;")
        self.graph_label.setAlignment(Qt.AlignCenter)
        self.graph_label.setMinimumHeight(150)
        stats_layout.addWidget(self.graph_label, 1)
        
        self.bilateral_label = QLabel("Bilateral")
        self.bilateral_label.setStyleSheet("background-color: #111; color: #444;")
        self.bilateral_label.setAlignment(Qt.AlignCenter)
        self.bilateral_label.setMinimumHeight(120)
        stats_layout.addWidget(self.bilateral_label, 1)
        
        preview_layout.addWidget(stats_panel, 1)
        preview_group.setLayout(preview_layout)
        layout.addWidget(preview_group)
        
        self.videos = [] # List of dicts: {'path': str, 'name': str, 'roi': tuple, 'start': int, 'end': int, 'status': str}
        self.current_video_idx = 0
        
    def toggle_controls(self, enabled):
        self.btn_dir.setEnabled(enabled)
        self.btn_body.setEnabled(enabled)
        self.btn_barbell.setEnabled(enabled)
        self.video_list.setEnabled(enabled)
        
    def select_directory(self):
        d = QFileDialog.getExistingDirectory(self, "Select Directory")
        if d:
            self.dir_label.setText(d)
            self.videos = []
            self.video_list.clear()
            
            for f in os.listdir(d):
                if f.lower().endswith(('.mp4', '.avi', '.mov')):
                    path = os.path.join(d, f)
                    # Create output folder name
                    name = os.path.splitext(f)[0]
                    out_dir = os.path.join(d, name)
                    
                    self.videos.append({
                        'path': path,
                        'name': name,
                        'out_dir': out_dir,
                        'roi': None,
                        'start': 0,
                        'end': -1,
                        'status': 'Pending'
                    })
                    
                    item = QListWidgetItem(f"{f} - Pending")
                    self.video_list.addItem(item)
            
            if self.videos:
                self.btn_body.setEnabled(True)
                self.btn_barbell.setEnabled(True)
                
    def run_body_analysis(self):
        self.toggle_controls(False)
        self.current_video_idx = 0
        self.process_next_body()
        
    def process_next_body(self):
        if self.current_video_idx >= len(self.videos):
            self.toggle_controls(True)
            QMessageBox.information(self, "Done", "Body analysis complete for all videos.")
            return
            
        video = self.videos[self.current_video_idx]
        self.update_status(self.current_video_idx, "Running Body Analysis...")
        
        self.worker = BatchBodyWorker(video['path'], video['out_dir'])
        self.worker.progress.connect(self.prog_body.setValue)
        self.worker.frame_ready.connect(self.update_preview)
        self.worker.finished.connect(self.body_finished)
        self.worker.start()
        
    def body_finished(self, success, msg):
        if success:
            self.update_status(self.current_video_idx, "Body Analysis Done")
        else:
            self.update_status(self.current_video_idx, f"Body Analysis Failed: {msg}")
            
        self.current_video_idx += 1
        self.process_next_body()
        
    def run_barbell_interactive(self):
        self.toggle_controls(False)
        self.current_video_idx = 0
        self.process_next_barbell()
        
    def process_next_barbell(self):
        if self.current_video_idx >= len(self.videos):
            self.toggle_controls(True)
            QMessageBox.information(self, "Done", "Barbell analysis complete for all videos.")
            return
            
        video = self.videos[self.current_video_idx]
        self.update_status(self.current_video_idx, "Running Interactive Analysis...")
        
        # Launch ui.py as subprocess
        self.proc = QProcess()
        self.proc.finished.connect(self.barbell_finished)
        
        # Pass video path and output directory
        args = ["ui.py", "--video", video['path'], "--output", video['out_dir']]
        self.proc.start(sys.executable, args)
        
    def barbell_finished(self, exit_code, exit_status):
        if exit_code == 0:
            self.update_status(self.current_video_idx, "Barbell Analysis Done")
        else:
            self.update_status(self.current_video_idx, "Barbell Analysis Skipped/Failed")
            
        self.current_video_idx += 1
        self.process_next_barbell()

    def update_preview(self, data):
        if isinstance(data, QImage):
            # Legacy/Tracker support
            self.set_image(self.preview_label, data)
            return
            
        # Rich data support
        if 'video' in data and data['video']:
            self.set_image(self.preview_label, data['video'])
        if 'graph' in data and data['graph']:
            self.set_image(self.graph_label, data['graph'])
        if 'bilateral' in data and data['bilateral']:
            self.set_image(self.bilateral_label, data['bilateral'])
        if 'metrics' in data:
            self.update_metrics_text(data['metrics'], data.get('dominance', {}))
            
    def set_image(self, label, img):
        scaled = QPixmap.fromImage(img).scaled(
            label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation
        )
        label.setPixmap(scaled)
        
    def update_metrics_text(self, metrics, dominance):
        if not metrics: return
        txt = "CURRENT METRICS:\n" + "="*30 + "\n"
        
        # Check if it's body analysis (has joint angles)
        if 'left_knee' in metrics or 'right_knee' in metrics:
            for k in ['left_knee', 'right_knee', 'left_hip', 'right_hip']:
                if k in metrics:
                    ang = metrics[k]
                    vel = metrics.get(f"{k}_vel", 0)
                    txt += f"{k.replace('_',' ').title():<15}: {ang:5.1f}° | {vel:5.1f}°/s\n"
            
            if dominance:
                txt += "\nDOMINANCE:\n" + "="*30 + "\n"
                for k, v in dominance.items():
                    txt += f"{k.title():<10}: {v}\n"
                    
        self.metrics_label.setText(txt)
        
    def update_status(self, idx, status):
        if 0 <= idx < len(self.videos):
            self.videos[idx]['status'] = status
            item = self.video_list.item(idx)
            if item:
                item.setText(f"{self.videos[idx]['name']} - {status}")

if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = SequenceManager()
    window.show()
    sys.exit(app.exec())
