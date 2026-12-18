# utils.py
import numpy as np
import mdtraj as mdt
from cba_tools.tasks import which

# Source - https://stackoverflow.com/a/27674608
def _exception_handler(exception_type, exception, traceback):
    print(f"{exception_type.__name__}: {exception}")

def suppress_tracebacks():
    import sys
    sys.excepthook = _exception_handler

def installed(command):
    result = which(command)
    return result.returncode == 0

class bcolors:
    HEADER = '\033[95m'
    OKBLUE = '\033[94m'
    OKCYAN = '\033[96m'
    OKGREEN = '\033[92m'
    WARNING = '\033[93m'
    FAIL = '\033[91m'
    ENDC = '\033[0m'
    BOLD = '\033[1m'
    UNDERLINE = '\033[4m'

def pen_quart(pen, n_heavy):
    '''
    Returns the estimated quartile into which the parmchk2 parameterization penalty falls

    The estimator is a linear function trained on 620 molecules from the
    PDB chemical components dictionary, 20 for each heavy-atom count between
    10 and 40. Results from both gaff and gaff2 parameterisations have been merged
    as there was no significant difference between them

    Args:
        pen: total parmchk2 parameterization penalty
        n_heavy: number of heavy atoms in the molecule

    Returns:
        int: predicted quartile (0-3)

    '''
    params = [
        [ 13.92, -184.4],
        [ 35.86, -381.4],
        [ 56.72, -251.8]
    ]
    def func(x, a, b):
        return x*a + b

    for i_quart in range(3):
        q_bound = func(n_heavy, *params[i_quart])
        q_bound = max(0, q_bound)
        if q_bound >= pen:
            return i_quart
    return 3

def get_charges(mol2file):
    '''
    Extracts the charges from a mol2 file and returns them as a numpy array
    
    '''
    mol2lines = mol2file.read_text().split('\n')
    collect = False
    charges = []
    for line in mol2lines:
        if '@<TRIPOS>BOND' in line:
            collect = False
        elif '@<TRIPOS>ATOM' in line:
            collect = True
        elif collect:
            fields = line.split()
            if fields:
                charges.append(float(fields[8]))

    return np.array(charges)

def contains_protein(pdbfile):
    """
    Checks if a PDB file contains protein residues

    Args:
        pdbfile: Path to the PDB file   

    Returns:
        bool: True if the PDB file contains protein residues, False otherwise       
    """

    traj = mdt.load(pdbfile)
    sel = traj.topology.select('protein')
    if len(sel) > 0:
        return True
    else:
        return False
