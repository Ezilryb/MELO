# Point d'entrée de l'exécutable (PyInstaller) : MMLab.exe
import multiprocessing

from mmlab_gui.app import main

if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()
