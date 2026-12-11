# CBA-Tools
A package providing useful tools for Amber-focussed MD simulation setup.

Updated for CompBioAsia 2027.

Assuming that you have the **Ambertools** package already installed (e.g. from conda), then installing the package makes available a couple of command-line utilities:

### yaspt

Provides a workflow that calls programs from **Ambertools** to complete all steps required to parameterize a biomolecular system, starting from a PDB format file of the solute.
```
usage: yaspt [-h] [-y YAML_FILE] [-v] [-t]

YASPT - Yet Another Simulation Preparation Tool

options:
  -h, --help            show this help message and exit
  -y, --yaml YAML_FILE  Input YAML file with system preparation parameters
  -v, --version         show program's version number and exit
  -t, --template        Output a template YAML file

```
#### Example (from test folder):
```
% yaspt -y abl_ligand.yml 
Checking input yaml file abl_ligand.yml:
  Warning: No value for parameter protein_ff provided, setting to default of ff14SB.
  Warning: No value for parameter ligand_ff provided, setting to default of gaff.
  Warning: No value for parameter target_pH provided, setting to default of 7.4.
  Warning: No value for parameter water_model provided, setting to default of TIP3P.
  Warning: No value for parameter target_ion_molarity provided, setting to default of 0.15.
  Warning: No value for parameter salt provided, setting to default of NaCl.
  Warning: No value for parameter padding provided, setting to default of 12.0.
  Validated YAML file written to abl_ligand/abl_ligand.yml

Checking source file abl_ligand_model_0.pdb using pdb4amber:
  No issues

Preparing protein structure using pdb2pqr and propka:
  Modified amino acid residue names:
    HIS14A -> HID14A
    HIS63A -> HID63A
    HIS129A -> HID129A
    HIS143A -> HID143A
    HIS164A -> HID164A
    HIS258A -> HID258A
  Leap-ready PDB file written to abl_ligand/abl_ligand.pdb

Preparing non-standard residues using antechamber and parmchk2:
  Note: Parameterization penalty for LIG: 1338.0
  Created mol2 file abl_ligand/LIG_gaff.mol2
  Created frcmod file abl_ligand/LIG_gaff.frcmod

Generating coordinate and topology files using tleap:
  Created restart file abl_ligand/abl_ligand.rst7
  Created topology file abl_ligand/abl_ligand.prmtop
  Saved leap input file as abl_ligand/abl_ligand_tleap.in
  Saved leap log file as abl_ligand/abl_ligand_tleap.log

```

### mesmy

Generates the script and input files to run a multi-step MD equilibration workflow

```
usage: mesmy [-h] -i INPCRD -p PRMTOP [--version]

Create a script for a multi-step Amber MD relaxation/equilibration workflow.

options:
  -h, --help           show this help message and exit
  -i, --inpcrd INPCRD  Input Amber CRD file.
  -p, --prmtop PRMTOP  Input Amber PRMTOP file.
  --version            show program's version number and exit

```


## Authors

* Charlie Laughton charles.laughton@nottingham.ac.uk
* Bindu Kolli hima-bindu.kolli@stfc.ac.uk
