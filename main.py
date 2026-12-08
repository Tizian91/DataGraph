"""DataGraph – extract data points from chart images."""
import sys

from PySide6.QtWidgets import QApplication

from datagraph.ui.main_window import MainWindow


def main():
    app = QApplication(sys.argv)
    app.setApplicationName("DataGraph")
    app.setStyle("Fusion")
    win = MainWindow()
    win.show()
    if len(sys.argv) > 1:
        path = sys.argv[1]
        if path.lower().endswith(".dgproj"):
            from datagraph.core.model import Project
            win.project = Project.load(path)
            win.project_path = path
            if win.project.image is not None:
                win.set_image()
            win.refresh_all()
        else:
            from datagraph.core.model import load_image
            import os
            win.new_project_with_image(load_image(path), os.path.basename(path))
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
