# Double-clic sous Windows : l'extension .pyw lance le logiciel SANS fenêtre de console.
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from mmlab_gui.app import main  # noqa: E402

main()
