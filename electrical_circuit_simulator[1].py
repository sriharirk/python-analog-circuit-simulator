"""
INTERACTIVE ELECTRICAL CIRCUIT SIMULATOR
RL, RC, Series RLC and Parallel RLC transient response
Numerical methods: Forward Euler and classical Fourth-Order Runge-Kutta (RK4)

Requirements:
    pip install numpy matplotlib

Run:
    python electrical_circuit_simulator.py

Model assumptions:
- Ideal components, zero initial energy, and a voltage source for RL, RC,
  and series RLC circuits.
- An ideal current source is used for the parallel RLC circuit.
- The parallel RLC model uses a resistor, inductor, and capacitor in parallel.
- Euler and RK4 are evaluated at the same fixed time step.
- The RK4 result is used as a numerical reference when calculating
  Euler-versus-RK4 differences; it is not an exact analytical solution.
"""

import csv
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg


# ---------------------------------------------------------------------
# Input source
# ---------------------------------------------------------------------

def source_value(t, amplitude, frequency, waveform):
    """Return the source value at time t."""
    if waveform == "Step":
        return amplitude
    if waveform == "Sine":
        return amplitude * np.sin(2.0 * np.pi * frequency * t)
    if waveform == "Square":
        return amplitude if np.sin(2.0 * np.pi * frequency * t) >= 0 else -amplitude
    return amplitude  # DC


# ---------------------------------------------------------------------
# Circuit differential equations
# State definitions:
# RL:             x = [i]
# RC:             x = [vC]
# Series RLC:     x = [q, i]
# Parallel RLC:   x = [v, iL]
# ---------------------------------------------------------------------

def circuit_derivative(circuit, t, x, p):
    R, L, C = p["R"], p["L"], p["C"]
    u = source_value(t, p["amplitude"], p["frequency"], p["waveform"])

    if circuit == "Series RL":
        i = x[0]
        return np.array([(u - R * i) / L], dtype=float)

    if circuit == "Series RC":
        vc = x[0]
        return np.array([(u - vc) / (R * C)], dtype=float)

    if circuit == "Series RLC":
        q, i = x
        return np.array([i, (u - R * i - q / C) / L], dtype=float)

    if circuit == "Parallel RLC":
        v, il = x
        # KCL: Is = v/R + C*dv/dt + iL
        # Inductor: v = L*diL/dt
        return np.array([(u - v / R - il) / C, v / L], dtype=float)

    raise ValueError("Unsupported circuit selected.")


# ---------------------------------------------------------------------
# Numerical integration
# ---------------------------------------------------------------------

def integrate_euler(derivative, times, initial_state):
    """Forward Euler integration."""
    result = np.zeros((len(times), len(initial_state)), dtype=float)
    result[0] = initial_state

    for k in range(len(times) - 1):
        h = times[k + 1] - times[k]
        result[k + 1] = result[k] + h * derivative(times[k], result[k])

    return result


def integrate_rk4(derivative, times, initial_state):
    """Classical fourth-order Runge-Kutta integration."""
    result = np.zeros((len(times), len(initial_state)), dtype=float)
    result[0] = initial_state

    for k in range(len(times) - 1):
        t = times[k]
        h = times[k + 1] - times[k]
        x = result[k]

        k1 = derivative(t, x)
        k2 = derivative(t + h / 2.0, x + h * k1 / 2.0)
        k3 = derivative(t + h / 2.0, x + h * k2 / 2.0)
        k4 = derivative(t + h, x + h * k3)

        result[k + 1] = x + (h / 6.0) * (k1 + 2*k2 + 2*k3 + k4)

    return result


# ---------------------------------------------------------------------
# Convert internal state variables into useful plotted quantities
# ---------------------------------------------------------------------

def calculate_outputs(circuit, states, times, p):
    R, L, C = p["R"], p["L"], p["C"]
    source = np.array([
        source_value(t, p["amplitude"], p["frequency"], p["waveform"])
        for t in times
    ])

    if circuit == "Series RL":
        current = states[:, 0]
        resistor_voltage = R * current
        return {
            "Inductor current (A)": current,
            "Resistor voltage (V)": resistor_voltage,
            "Source voltage (V)": source,
        }

    if circuit == "Series RC":
        capacitor_voltage = states[:, 0]
        current = (source - capacitor_voltage) / R
        return {
            "Capacitor voltage (V)": capacitor_voltage,
            "Circuit current (A)": current,
            "Source voltage (V)": source,
        }

    if circuit == "Series RLC":
        charge, current = states[:, 0], states[:, 1]
        capacitor_voltage = charge / C
        resistor_voltage = R * current
        inductor_voltage = source - resistor_voltage - capacitor_voltage
        return {
            "Circuit current (A)": current,
            "Capacitor voltage (V)": capacitor_voltage,
            "Resistor voltage (V)": resistor_voltage,
            "Inductor voltage (V)": inductor_voltage,
            "Source voltage (V)": source,
        }

    if circuit == "Parallel RLC":
        voltage, inductor_current = states[:, 0], states[:, 1]
        resistor_current = voltage / R
        capacitor_current = np.gradient(voltage, times)
        capacitor_current *= C
        return {
            "Common branch voltage (V)": voltage,
            "Inductor current (A)": inductor_current,
            "Resistor current (A)": resistor_current,
            "Capacitor current (A)": capacitor_current,
            "Source current (A)": source,
        }

    raise ValueError("Unsupported circuit selected.")


# ---------------------------------------------------------------------
# Main graphical application
# ---------------------------------------------------------------------

class CircuitSimulator:
    def __init__(self, root):
        self.root = root
        self.root.title("Python Electrical Circuit Simulator — Euler and RK4")
        self.root.geometry("1250x820")
        self.root.minsize(1000, 680)

        self.results = None
        self.parameters = None
        self.circuit = None

        self._build_interface()
        self._update_parameter_visibility()

    def _build_interface(self):
        title = ttk.Label(
            self.root,
            text="INTERACTIVE ELECTRICAL CIRCUIT SIMULATOR",
            font=("Arial", 17, "bold")
        )
        title.pack(pady=(10, 2))

        subtitle = ttk.Label(
            self.root,
            text="Transient response analysis using Forward Euler and RK4",
            font=("Arial", 10)
        )
        subtitle.pack(pady=(0, 8))

        main = ttk.Frame(self.root, padding=8)
        main.pack(fill=tk.BOTH, expand=True)

        controls = ttk.LabelFrame(main, text="Simulation settings", padding=10)
        controls.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 8))

        plot_area = ttk.Frame(main)
        plot_area.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)

        self.vars = {
            "circuit": tk.StringVar(value="Series RLC"),
            "R": tk.StringVar(value="100"),
            "L": tk.StringVar(value="0.1"),
            "C": tk.StringVar(value="0.0001"),
            "amplitude": tk.StringVar(value="10"),
            "frequency": tk.StringVar(value="50"),
            "waveform": tk.StringVar(value="Step"),
            "duration": tk.StringVar(value="0.1"),
            "dt": tk.StringVar(value="0.00001"),
        }

        self._add_combo(controls, "Circuit type", "circuit",
                        ["Series RL", "Series RC", "Series RLC", "Parallel RLC"])
        self._add_entry(controls, "Resistance R (ohm)", "R")
        self._add_entry(controls, "Inductance L (H)", "L")
        self._add_entry(controls, "Capacitance C (F)", "C")

        ttk.Separator(controls).pack(fill=tk.X, pady=8)
        self._add_combo(controls, "Input waveform", "waveform",
                        ["Step", "DC", "Sine", "Square"])
        self._add_entry(controls, "Source amplitude (V or A)", "amplitude")
        self._add_entry(controls, "Frequency (Hz)", "frequency")
        ttk.Separator(controls).pack(fill=tk.X, pady=8)
        self._add_entry(controls, "Simulation duration (s)", "duration")
        self._add_entry(controls, "Time step dt (s)", "dt")

        ttk.Button(
            controls, text="RUN SIMULATION", command=self.run_simulation
        ).pack(fill=tk.X, pady=(12, 5))

        ttk.Button(
            controls, text="EXPORT CSV DATA", command=self.export_csv
        ).pack(fill=tk.X, pady=5)

        ttk.Button(
            controls, text="CLEAR PLOTS", command=self.clear_plots
        ).pack(fill=tk.X, pady=5)

        help_text = (
            "Notes:\n"
            "• RL, RC and series RLC use a voltage source.\n"
            "• Parallel RLC uses a current source.\n"
            "• Initial stored energy is zero.\n"
            "• Euler and RK4 use the same time step.\n"
            "• Smaller dt generally improves accuracy,\n"
            "  but increases computation time."
        )
        ttk.Label(controls, text=help_text, justify=tk.LEFT,
                  wraplength=235).pack(anchor=tk.W, pady=(15, 0))

        self.figure, (self.ax_main, self.ax_error) = plt.subplots(
            2, 1, figsize=(9, 7), sharex=True,
            gridspec_kw={"height_ratios": [3, 1]}
        )
        self.figure.tight_layout(pad=3.0)

        self.canvas = FigureCanvasTkAgg(self.figure, master=plot_area)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        self.status = tk.StringVar(value="Enter circuit parameters and run a simulation.")
        ttk.Label(self.root, textvariable=self.status, relief=tk.SUNKEN,
                  anchor=tk.W).pack(fill=tk.X, side=tk.BOTTOM)

    def _add_entry(self, parent, label, key):
        frame = ttk.Frame(parent)
        frame.pack(fill=tk.X, pady=3)
        ttk.Label(frame, text=label, width=24).pack(anchor=tk.W)
        ttk.Entry(frame, textvariable=self.vars[key], width=20).pack(anchor=tk.W)

    def _add_combo(self, parent, label, key, values):
        frame = ttk.Frame(parent)
        frame.pack(fill=tk.X, pady=3)
        ttk.Label(frame, text=label, width=24).pack(anchor=tk.W)
        combo = ttk.Combobox(
            frame, textvariable=self.vars[key], values=values,
            state="readonly", width=18
        )
        combo.pack(anchor=tk.W)
        if key == "circuit":
            combo.bind("<<ComboboxSelected>>",
                       lambda event: self._update_parameter_visibility())

    def _update_parameter_visibility(self):
        # L and C are retained for a simple interface. The selected model
        # determines which of them are physically used.
        pass

    def _read_parameters(self):
        try:
            p = {
                "R": float(self.vars["R"].get()),
                "L": float(self.vars["L"].get()),
                "C": float(self.vars["C"].get()),
                "amplitude": float(self.vars["amplitude"].get()),
                "frequency": float(self.vars["frequency"].get()),
                "duration": float(self.vars["duration"].get()),
                "dt": float(self.vars["dt"].get()),
                "waveform": self.vars["waveform"].get(),
            }
        except ValueError:
            raise ValueError("All parameter fields must contain valid numbers.")

        if p["R"] <= 0:
            raise ValueError("Resistance R must be greater than zero.")
        if p["L"] <= 0:
            raise ValueError("Inductance L must be greater than zero.")
        if p["C"] <= 0:
            raise ValueError("Capacitance C must be greater than zero.")
        if p["duration"] <= 0 or p["dt"] <= 0:
            raise ValueError("Duration and time step must be greater than zero.")
        if p["frequency"] < 0:
            raise ValueError("Frequency cannot be negative.")
        if p["dt"] >= p["duration"]:
            raise ValueError("Time step must be smaller than simulation duration.")

        steps = int(np.ceil(p["duration"] / p["dt"]))
        if steps > 1_000_000:
            raise ValueError("Too many time steps. Increase dt or reduce duration.")

        return p

    def run_simulation(self):
        try:
            p = self._read_parameters()
            circuit = self.vars["circuit"].get()

            number_of_steps = int(np.ceil(p["duration"] / p["dt"]))
            times = np.linspace(0.0, p["duration"], number_of_steps + 1)

            if circuit in ("Series RL", "Series RC"):
                initial_state = np.array([0.0])
            else:
                initial_state = np.array([0.0, 0.0])

            derivative = lambda t, x: circuit_derivative(circuit, t, x, p)

            euler_states = integrate_euler(derivative, times, initial_state)
            rk4_states = integrate_rk4(derivative, times, initial_state)

            euler_outputs = calculate_outputs(circuit, euler_states, times, p)
            rk4_outputs = calculate_outputs(circuit, rk4_states, times, p)

            self.results = {
                "times": times,
                "euler_states": euler_states,
                "rk4_states": rk4_states,
                "euler_outputs": euler_outputs,
                "rk4_outputs": rk4_outputs,
            }
            self.parameters = p
            self.circuit = circuit

            self._draw_plots()
            self._show_accuracy()
            self.status.set(
                f"Completed: {circuit} | {len(times)} samples | "
                f"dt = {times[1] - times[0]:.4g} s"
            )

        except (ValueError, FloatingPointError, OverflowError) as error:
            messagebox.showerror("Simulation error", str(error))

    def _draw_plots(self):
        self.ax_main.clear()
        self.ax_error.clear()

        times = self.results["times"]
        euler = self.results["euler_outputs"]
        rk4 = self.results["rk4_outputs"]

        # Plot every physical output except the source, which is common
        # to both methods and would otherwise clutter the comparison.
        output_names = [name for name in rk4 if "Source " not in name]
        for name in output_names:
            self.ax_main.plot(times, rk4[name], linewidth=2,
                              label=f"{name} — RK4")
            self.ax_main.plot(times, euler[name], linestyle="--",
                              linewidth=1, alpha=0.8,
                              label=f"{name} — Euler")

            error = np.abs(euler[name] - rk4[name])
            self.ax_error.plot(times, error, label=name)

        self.ax_main.set_title(f"{self.circuit}: transient response")
        self.ax_main.set_ylabel("Voltage (V) / Current (A)")
        self.ax_main.grid(True, alpha=0.3)
        self.ax_main.legend(fontsize=8, loc="best")

        self.ax_error.set_title("Absolute difference: |Euler − RK4|")
        self.ax_error.set_xlabel("Time (s)")
        self.ax_error.set_ylabel("Absolute error")
        self.ax_error.grid(True, alpha=0.3)
        if output_names:
            self.ax_error.legend(fontsize=8, loc="best")

        self.figure.tight_layout()
        self.canvas.draw()

    def _show_accuracy(self):
        euler = self.results["euler_outputs"]
        rk4 = self.results["rk4_outputs"]

        lines = ["Euler versus RK4 comparison (RK4 is the numerical reference):"]
        for name in rk4:
            if "Source " in name:
                continue
            difference = np.abs(euler[name] - rk4[name])
            max_error = float(np.max(difference))
            rmse = float(np.sqrt(np.mean((euler[name] - rk4[name]) ** 2)))
            lines.append(f"{name}: max difference = {max_error:.6g}, "
                         f"RMSE = {rmse:.6g}")

        self.status.set(self.status.get() + " | " + " ; ".join(lines))

    def export_csv(self):
        if self.results is None:
            messagebox.showinfo("No data", "Run a simulation before exporting.")
            return

        filename = filedialog.asksaveasfilename(
            title="Save simulation data",
            defaultextension=".csv",
            filetypes=[("CSV files", "*.csv")]
        )
        if not filename:
            return

        times = self.results["times"]
        euler = self.results["euler_outputs"]
        rk4 = self.results["rk4_outputs"]

        try:
            with open(filename, "w", newline="", encoding="utf-8") as file:
                writer = csv.writer(file)
                headers = ["Time (s)"]
                for name in rk4:
                    headers.extend([f"{name} - Euler", f"{name} - RK4"])
                writer.writerow(headers)

                for index, t in enumerate(times):
                    row = [t]
                    for name in rk4:
                        row.extend([euler[name][index], rk4[name][index]])
                    writer.writerow(row)

            messagebox.showinfo("Export successful",
                                f"Simulation data saved to:\n{filename}")
        except OSError as error:
            messagebox.showerror("Export error", str(error))

    def clear_plots(self):
        self.ax_main.clear()
        self.ax_error.clear()
        self.ax_main.set_title("Run a simulation to display results")
        self.ax_main.grid(True, alpha=0.3)
        self.ax_error.grid(True, alpha=0.3)
        self.canvas.draw()
        self.results = None
        self.status.set("Plots cleared.")


def main():
    root = tk.Tk()
    CircuitSimulator(root)
    root.mainloop()


if __name__ == "__main__":
    main()
