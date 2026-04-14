import tkinter as tk
from tkinter import ttk, messagebox, filedialog
import numpy as np
import sympy as sp
import csv

class AppEDOTarea:
    def __init__(self, root):
        self.root = root
        self.root.title("Tarea Runge-Kutta: Solucionador de EDOs")
        self.root.geometry("950x650")

        # Variables
        self.f_str = tk.StringVar(value="x*sqrt(y)")
        self.x0 = tk.DoubleVar(value=1.0)
        self.y0 = tk.DoubleVar(value=4.0)
        self.xf = tk.DoubleVar(value=10.0)
        self.h = tk.DoubleVar(value=0.1)
        self.metodo = tk.StringVar(value="Runge-Kutta 4")

        self.setup_ui()

    def setup_ui(self):
        input_frame = ttk.LabelFrame(self.root, text=" Parámetros de la EDO ", padding=10)
        input_frame.pack(fill="x", padx=10, pady=5)

        fields = [
            ("Función f(x,y):", self.f_str, 0, 0),
            ("Valor inicial x0:", self.x0, 1, 0),
            ("Valor inicial y0:", self.y0, 1, 2),
            ("Evaluar hasta xf:", self.xf, 2, 0),
            ("Tamaño de paso h:", self.h, 2, 2)
        ]

        for text, var, r, c in fields:
            ttk.Label(input_frame, text=text).grid(row=r, column=c, sticky="w", pady=2)
            ttk.Entry(input_frame, textvariable=var, width=25).grid(row=r, column=c+1, padx=5, pady=2)

        ttk.Label(input_frame, text="Método:").grid(row=3, column=0, sticky="w")
        self.combo = ttk.Combobox(input_frame, textvariable=self.metodo, state="readonly", 
                                  values=["Euler", "Euler Mejorado", "Runge-Kutta 4"])
        self.combo.grid(row=3, column=1, padx=5, pady=10, sticky="w")

        btn_calc = ttk.Button(input_frame, text="EJECUTAR Y GUARDAR CSV", command=self.ejecutar)
        btn_calc.grid(row=3, column=2, columnspan=2, sticky="we", padx=5)

        table_frame = ttk.LabelFrame(self.root, text=" Vista Previa: Últimos 20 registros (incluyendo final) ", padding=5)
        table_frame.pack(fill="both", expand=True, padx=10, pady=5)

        self.tree = ttk.Treeview(table_frame, show="headings")
        self.tree.pack(fill="both", expand=True)
        
        vsb = ttk.Scrollbar(table_frame, orient="vertical", command=self.tree.yview)
        vsb.pack(side='right', fill='y')
        self.tree.configure(yscrollcommand=vsb.set)

    def obtener_encabezados(self, met):
        if met == "Euler":
            return ["n", "xn", "yn", "f(xn, yn)"]
        elif met == "Euler Mejorado":
            return ["n", "xn", "yn*", "yn"]
        else: # RK4
            return ["n", "xn", "k1", "k2", "k3", "k4", "yn"]

    def ejecutar(self):
        try:
            x_s, y_s = sp.symbols('x y')
            # Convertir a minúsculas y usamos convert_xor para permitir usar '^' como potencia
            expr_sym = sp.sympify(self.f_str.get().lower(), convert_xor=True)
            f_np = sp.lambdify((x_s, y_s), expr_sym, 'numpy')

            x = self.x0.get()
            y = self.y0.get()
            xf = self.xf.get()
            h = self.h.get()
            met = self.metodo.get()
            
            pasos = int(round((xf - x) / h))
            if pasos <= 0: raise ValueError("xf debe ser mayor a x0")

            file_path = filedialog.asksaveasfilename(defaultextension=".csv", filetypes=[("CSV", "*.csv")])
            if not file_path: return

            headers = self.obtener_encabezados(met)
            
            self.tree["columns"] = headers
            for h_col in headers: self.tree.heading(h_col, text=h_col)
            for item in self.tree.get_children(): self.tree.delete(item)

            ultimos_registros = []

            with open(file_path, mode='w', newline='') as file:
                writer = csv.writer(file)
                writer.writerow(headers)

                # Fila Inicial (n=0)
                if met == "Euler":
                    row = [0, round(x, 6), round(y, 8), round(float(f_np(x, y)), 8)]
                elif met == "Euler Mejorado":
                    row = [0, round(x, 6), "-", round(y, 8)]
                else:
                    row = [0, round(x, 6), "-", "-", "-", "-", round(y, 8)]
                
                writer.writerow(row)
                ultimos_registros.append(row)

                for n in range(1, pasos + 1):
                    if met == "Euler":
                        fn = float(f_np(x, y))
                        y_next = y + h * fn
                        x_next = x + h
                        row = [n, round(x_next, 6), round(y_next, 8), round(float(f_np(x_next, y_next)), 8)]

                    elif met == "Euler Mejorado":
                        k1 = float(f_np(x, y))
                        y_pred = y + h * k1
                        x_next = x + h
                        y_next = y + (h/2) * (k1 + float(f_np(x_next, y_pred)))
                        row = [n, round(x_next, 6), round(y_pred, 8), round(y_next, 8)]

                    elif met == "Runge-Kutta 4":
                        k1 = float(f_np(x, y))
                        k2 = float(f_np(x + h/2, y + h*k1/2))
                        k3 = float(f_np(x + h/2, y + h*k2/2))
                        k4 = float(f_np(x + h, y + h*k3))
                        y_next = y + (h/6) * (k1 + 2*k2 + 2*k3 + k4)
                        x_next = x + h
                        row = [n, round(x_next, 6), round(k1, 8), round(k2, 8), round(k3, 8), round(k4, 8), round(y_next, 8)]

                    writer.writerow(row)
                    x, y = x_next, y_next

                    ultimos_registros.append(row)
                    if len(ultimos_registros) > 20:
                        ultimos_registros.pop(0)

            for r in ultimos_registros:
                self.tree.insert("", "end", values=r)

            messagebox.showinfo("Éxito", f"Cálculo completado.\nArchivo: {file_path}")

        except Exception as e:
            messagebox.showerror("Error", f"Detalle: {e}")

if __name__ == "__main__":
    root = tk.Tk()
    app = AppEDOTarea(root)
    root.mainloop()