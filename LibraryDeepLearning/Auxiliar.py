from IPython import get_ipython

class bcolors:
    HEADER = '\033[95m'
    OKBLUE = '\033[94m'
    OKCYAN = '\033[96m'
    OKGREEN = '\033[92m'
    WARNING = '\033[93m'
    FAIL = '\033[31m'
    DEBUG = '\033[46m'
    ENDC = '\033[0m'
    BOLD = '\033[1m'
    UNDERLINE = '\033[4m'

def printError(text) -> None:
    print(bcolors.FAIL + bcolors.BOLD + text + bcolors.ENDC )

def printWarning(text) -> None:
    print(bcolors.WARNING + text + bcolors.ENDC )

def printDebug(text) -> None:
    print(bcolors.DEBUG + text + bcolors.ENDC )


def is_notebook() -> bool:
    try:
        shell = get_ipython().__class__.__name__
        if shell == 'ZMQInteractiveShell':
            return True   # Jupyter notebook or qtconsole
        elif shell == 'TerminalInteractiveShell':
            return False  # Terminal running IPython
        else:
            return False  # Other type (?)
    except NameError:
        return False      # Probably standard Python interpreter