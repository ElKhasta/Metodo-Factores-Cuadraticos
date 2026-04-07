import customtkinter as ctk
from tkinter import messagebox
import numpy as np
import sympy as sp
import cmath
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import matplotlib.pyplot as plt

ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")

class VentanaTabla(ctk.CTkToplevel):
    def __init__(self, historial, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.title("Historial de Iteraciones")
        self.geometry("600x400")
        
        frame = ctk.CTkScrollableFrame(self)
        frame.pack(fill="both", expand=True, padx=10, pady=10)
        
        headers = ["Iter", "p", "q", "Error"]
        for i, h in enumerate(headers):
            ctk.CTkLabel(frame, text=h, font=("Arial", 12, "bold")).grid(row=0, column=i, padx=20)

        for r_idx, fila in enumerate(historial, start=1):
            for c_idx, val in enumerate(fila):
                ctk.CTkLabel(frame, text=str(val)).grid(row=r_idx, column=c_idx, padx=20)

class AppBairstow(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.title("Método de Factores Cuadráticos")
        self.geometry("1100x600")
        self.historial = []

        # --- Layout Principal ---
        self.grid_columnconfigure(0, weight=1) # Panel control
        self.grid_columnconfigure(1, weight=2) # Panel gráfica
        self.grid_rowconfigure(0, weight=1)

        # --- Panel Izquierdo (Controles) ---
        self.p_control = ctk.CTkFrame(self, corner_radius=0)
        self.p_control.grid(row=0, column=0, sticky="nsew", padx=20, pady=20)

        self.lbl_t = ctk.CTkLabel(self.p_control, text="Ecuación de Grado 4", font=("Arial", 20, "bold"))
        self.lbl_t.pack(pady=20)

        self.entry_eq = ctk.CTkEntry(self.p_control, placeholder_text="Ej: x**4 - 5*x**2 + 4", width=300)
        self.entry_eq.pack(pady=10)
        self.entry_eq.insert(0, "x**4 - 3*x**2 + 2")

        self.btn_calc = ctk.CTkButton(self.p_control, text="Calcular y Graficar", command=self.procesar)
        self.btn_calc.pack(pady=10)

        self.btn_hist = ctk.CTkButton(self.p_control, text="Ver Iteraciones", command=self.ver_tabla, state="disabled")
        self.btn_hist.pack(pady=5)

        self.txt_res = ctk.CTkTextbox(self.p_control, height=200, font=("Consolas", 12))
        self.txt_res.pack(pady=20, padx=20, fill="x")

        # --- Panel Derecho (Gráfica) ---
        self.p_graph = ctk.CTkFrame(self, fg_color="white")
        self.p_graph.grid(row=0, column=1, sticky="nsew", padx=20, pady=20)
        self.fig, self.ax = plt.subplots(figsize=(5, 4), dpi=100)
        self.canvas = FigureCanvasTkAgg(self.fig, master=self.p_graph)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)

    def obtener_coeficientes(self, texto):
        try:
            expr = sp.sympify(texto)
            vars = expr.free_symbols
            if not vars: raise ValueError("No hay variables")
            var = list(vars)[0]
            poly = sp.Poly(expr, var)
            coeffs = [float(c) for c in poly.all_coeffs()]
            
            # Rellenar con ceros si faltan términos intermedios
            if len(coeffs) < 5:
                # Esto es para asegurar que si ponen x**4 + 1, detecte los ceros
                gr = poly.degree()
                full_coeffs = [float(poly.coeff_monomial(var**i)) for i in range(gr, -1, -1)]
                coeffs = full_coeffs
            
            if len(coeffs) != 5:
                raise ValueError("Debe ser grado 4 (5 coeficientes)")
            return coeffs, var
        except Exception as e:
            messagebox.showerror("Error de Entrada", f"Sintaxis inválida: {e}")
            return None, None

    def factor_grado4(self, a):
        self.historial = []
        #valores para p y q iniciales
        p, q = a[3]/a[2], a[4]/a[2]
        tol = 1e-6
        for i in range(100):
            b0 = a[0]
            b1 = a[1] - p*b0
            b2 = a[2] - p*b1 - q*b0
            b3 = a[3] - p*b2 - q*b1
            b4 = a[4] - p*b3 - q*b2
            
            c0 = b0
            c1 = b1 - p*c0
            c2 = b2 - p*c1 - q*c0
            c3 = b3 - p*c2 - q*c1
            
            det = c2**2 - c3*c1
            if abs(det) < 1e-12: break
            
            dp = (b3*c2 - b4*c1) / det
            dq = (b4*c2 - b3*c3) / det
            
            err = abs(dp) + abs(dq)
            self.historial.append([i+1, f"{p:.4f}", f"{q:.4f}", f"{err:.6f}"])
            
            p += dp
            q += dq
            if err < tol: break
        return p, q, b1, b2

    def procesar(self):
        a, var = self.obtener_coeficientes(self.entry_eq.get())
        if not a: return

        # Algoritmo
        p, q, b1, b2 = self.factor_grado4(a)
        
        # Raíces
        def resolver_cuad(A, B, C):
            d = B**2 - 4*A*C
            return [(-B + cmath.sqrt(d))/(2*A), (-B - cmath.sqrt(d))/(2*A)]

        r_f1 = resolver_cuad(1, p, q)
        r_f2 = resolver_cuad(a[0], b1, b2)
        todas = r_f1 + r_f2

        # Mostrar resultados
        self.txt_res.delete("0.0", "end")
        res_str = f"Variable detectada: {var}\n"
        res_str += f"Factor 1: {var}² + ({p:.3f}){var} + ({q:.3f})\n"
        res_str += "-"*30 + "\n"
        for i, r in enumerate(todas, 1):
            res_str += f"r{i} = {r:.4f}\n"
        self.txt_res.insert("0.0", res_str)
        self.btn_hist.configure(state="normal")

        # Gráfica
        self.ax.clear()
        f_num = sp.lambdify(var, sp.sympify(self.entry_eq.get()), "numpy")
        x_vals = np.linspace(-5, 5, 400)
        y_vals = f_num(x_vals)
        
        self.ax.plot(x_vals, y_vals, label="f(x)", color="#1F6AA5")
        self.ax.axhline(0, color='black', lw=1)
        self.ax.axvline(0, color='black', lw=1)
        
        # Marcar raíces reales
        reales = [r.real for r in todas if abs(r.imag) < 1e-5]
        self.ax.plot(reales, [0]*len(reales), 'ro', label="Raíces Reales")
        
        self.ax.legend()
        self.ax.set_title(f"Gráfica del Polinomio en {var}")
        self.canvas.draw()

    def ver_tabla(self):
        VentanaTabla(self.historial)

if __name__ == "__main__":
    app = AppBairstow()
    app.mainloop()