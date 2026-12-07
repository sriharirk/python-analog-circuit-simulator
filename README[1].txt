ELECTRICAL CIRCUIT SIMULATOR
===========================

Files:
- electrical_circuit_simulator.py: Main Python application.
- requirements.txt: Required third-party Python packages.

REQUIREMENTS
------------
Install Python 3 and then install the packages listed in requirements.txt.
Tkinter is usually included with standard Python installations. On some
Linux distributions, Tkinter may need to be installed separately.

INSTALLATION
------------
Open a terminal or command prompt in this folder and run:

    python -m pip install -r requirements.txt

RUN THE PROGRAM
----------------
Run:

    python electrical_circuit_simulator.py

The application provides RL, RC, series RLC and parallel RLC simulations
using Forward Euler and fourth-order Runge-Kutta (RK4) methods.
Simulation results can be plotted and exported to CSV.
