"""
Trabalho vivencial - Controle Clássico: Filtro Sallen-Key e projeto PID.

Script auxiliar: calcula e exibe apenas os resultados (terminal + janela gráfica)
e salva tudo em disco:
    <pasta do script>/resultados/qN.xlsx  -> tabelas e valores calculados
    <pasta do script>/resultados/qN.png   -> figura com os gráficos
O índice N é incrementado automaticamente a cada execução (q1, q2, q3, ...).

A explicação da teoria fica a cargo do relatório.

Bibliotecas: numpy, matplotlib, python-control (import control).
Para o Excel: pandas + openpyxl.
"""

import re
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import control as ct


# ============================================================
# PARÂMETROS DE ENTRADA (valores nominais do enunciado)
# ============================================================
R1, R2 = 82e3, 82e3        # [ohm]
C1, C2 = 1e-6, 1e-6        # [F]
R3, R4 = 10e3, 16e3        # [ohm]

# --- Parte C: ganhos escolhidos para P e PI (ajuste conforme seu critério) ---
KP_P = 0.5                 # controlador P
KP_PI, KI_PI = 0.5, 2.0    # controlador PI
KP_SWEEP = [0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0]  # varredura do controlador P

# --- Parte D: especificações e escolha dos polos desejados ---
MP_MAX = 0.30              # sobressinal máximo (30 %)
TS_MAX = 3.0               # tempo de acomodação máximo (2 %) [s]
ZETA_D = 0.7               # amortecimento desejado
OMEGA_D = 6.0              # frequência natural desejada [rad/s] (gera Kp, Ki, Kd > 0)
ALPHA = 5 * ZETA_D * OMEGA_D   # terceiro polo em s = -alpha

T_FINAL = 10.0             # horizonte de simulação [s]
N_POINTS = 5000            # número de pontos da simulação

# --- Saída em disco ---
OUTPUT_DIR_NAME = "resultados"   # pasta criada ao lado deste script
FILE_PREFIX = "q"                # nomes: q1, q2, q3, ...


# ============================================================
# UTILITÁRIOS DE SAÍDA (pasta, indexação, formatação, Excel)
# ============================================================
def create_output_dir(base_dir=None):
    """Cria (se não existir) a pasta de resultados ao lado do script."""
    base = Path(base_dir) if base_dir else Path(__file__).resolve().parent
    out = base / OUTPUT_DIR_NAME
    out.mkdir(parents=True, exist_ok=True)
    return out


def next_output_index(out_dir):
    """Próximo índice livre: lê os arquivos qN.* existentes e retorna max(N) + 1."""
    pattern = re.compile(rf"^{FILE_PREFIX}(\d+)\.(xlsx|png)$")
    indices = [int(m.group(1)) for f in out_dir.iterdir()
               if (m := pattern.match(f.name))]
    return max(indices, default=0) + 1


def finite_or_text(value, text="não acomoda"):
    """Troca inf/nan por texto (inf em células do Excel gera arquivo inválido)."""
    if value is None or (isinstance(value, float) and not np.isfinite(value)):
        return text
    return value


def format_complex_list(values):
    """Converte uma lista de números complexos em texto 'a+bj; c-dj'."""
    return "; ".join(f"{v.real:.4f}{v.imag:+.4f}j" for v in values)


def print_section(title):
    """Imprime um cabeçalho de seção no terminal."""
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)


def print_table(title, df):
    """Imprime um DataFrame no terminal com número fixo de casas decimais."""
    print(f"\n{title}")
    print(df.to_string(index=False, float_format=lambda v: f"{v:.6f}"))


def autofit_columns(worksheet):
    """Ajusta a largura das colunas de uma planilha do openpyxl ao conteúdo."""
    for column in worksheet.columns:
        width = max(len(str(c.value)) if c.value is not None else 0 for c in column)
        worksheet.column_dimensions[column[0].column_letter].width = width + 3


def save_excel(sheets, path):
    """
    Salva um dicionário {nome_da_aba: [(título, DataFrame), ...]} em um .xlsx.
    Várias tabelas na mesma aba são empilhadas, com o título acima de cada uma.
    """
    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        for sheet_name, tables in sheets.items():
            row = 0
            for title, df in tables:
                pd.DataFrame([[title]]).to_excel(
                    writer, sheet_name=sheet_name, startrow=row,
                    index=False, header=False)
                df.to_excel(writer, sheet_name=sheet_name, startrow=row + 1,
                            index=False)
                row += len(df) + 4
            autofit_columns(writer.sheets[sheet_name])


# ============================================================
# PARTE A - MODELAGEM DO FILTRO
# ============================================================
def compute_kf(r3, r4):
    """Ganho estático do amplificador não inversor: Kf = 1 + R4/R3."""
    return 1 + r4 / r3


def compute_wn(r1, r2, c1, c2):
    """Frequência natural [rad/s]: wn = 1/sqrt(C1*C2*R1*R2)."""
    return 1 / np.sqrt(c1 * c2 * r1 * r2)


def compute_fn(wn):
    """Frequência natural em Hz: fn = wn/(2*pi)."""
    return wn / (2 * np.pi)


def compute_zeta(r1, r2, c1, c2, kf, wn):
    """Amortecimento relativo (Eq. 2 do enunciado)."""
    return (1 / (2 * wn)) * (1 / (c2 * r2) + 1 / (c2 * r1) + (1 - kf) / (c1 * r1))


def compute_plant_coefficients(kf, wn, zeta):
    """Coeficientes de G(s) = b / (s^2 + a1 s + a0)."""
    b = kf * wn ** 2
    a1 = 2 * zeta * wn
    a0 = wn ** 2
    return b, a1, a0


def build_plant(b, a1, a0):
    """Cria a função de transferência da planta com python-control."""
    return ct.tf([b], [1, a1, a0])


def format_plant_string(b, a1, a0):
    """Texto de G(s) para impressão e para o Excel."""
    return f"G(s) = {b:.4f} / (s^2 + {a1:.4f} s + {a0:.4f})"


def build_parameters_table(kf, wn, fn, zeta, b, a1, a0, dc_gain):
    """Tabela com os parâmetros do circuito e os coeficientes de G(s)."""
    rows = [
        ("Kf", kf, "adimensional"),
        ("wn", wn, "rad/s"),
        ("fn", fn, "Hz"),
        ("zeta", zeta, "adimensional"),
        ("b", b, "rad^2/s^2"),
        ("a1", a1, "rad/s"),
        ("a0", a0, "rad^2/s^2"),
        ("Ganho DC", dc_gain, "adimensional"),
    ]
    return pd.DataFrame(rows, columns=["Grandeza", "Valor", "Unidade"])


def build_poles_zeros_table(plant):
    """Tabela de polos e zeros (parte real e imaginária)."""
    rows = [("Polo", p.real, p.imag) for p in ct.poles(plant)]
    rows += [("Zero", z.real, z.imag) for z in ct.zeros(plant)]
    return pd.DataFrame(rows, columns=["Tipo", "Parte real", "Parte imaginária"])


# ============================================================
# PARTE B - ROUTH-HURWITZ E LGR
# ============================================================
def routh_table(coeffs):
    """
    Constrói a tabela de Routh de um polinômio (coeficientes em ordem
    decrescente de potência). Retorna array (n+1) x ncol.
    """
    coeffs = np.array(coeffs, dtype=float)
    n = len(coeffs) - 1
    ncol = int(np.ceil((n + 1) / 2))
    table = np.zeros((n + 1, ncol))
    table[0, :len(coeffs[0::2])] = coeffs[0::2]
    table[1, :len(coeffs[1::2])] = coeffs[1::2]
    for i in range(2, n + 1):
        for j in range(ncol - 1):
            table[i, j] = (table[i - 1, 0] * table[i - 2, j + 1]
                           - table[i - 2, 0] * table[i - 1, j + 1]) / table[i - 1, 0]
    return table


def count_sign_changes(table):
    """Número de mudanças de sinal na primeira coluna da tabela de Routh."""
    first_col = table[:, 0]
    return int(np.sum(np.sign(first_col[:-1]) != np.sign(first_col[1:])))


def build_routh_dataframe(coeffs, title):
    """Tabela de Routh em formato DataFrame (uma linha por potência de s)."""
    table = routh_table(coeffs)
    n = len(coeffs) - 1
    columns = [f"Coluna {j + 1}" for j in range(table.shape[1])]
    df = pd.DataFrame(table, columns=columns)
    df.insert(0, "Linha", [f"s^{n - i}" for i in range(n + 1)])
    changes = count_sign_changes(table)
    return title, df, changes


def proportional_closed_loop_poly(b, a1, a0, k):
    """Polinômio característico de 1 + K G(s) = 0: s^2 + a1 s + (a0 + K b)."""
    return [1.0, a1, a0 + k * b]


def ultimate_gain_exists(b, a1, a0):
    """
    Verifica se existe Ku > 0 finito: a condição de Routh para
    s^2 + a1 s + (a0 + K b) exige a1 > 0 e (a0 + K b) > 0.
    Existe Ku finito somente se (a0 + K b) puder zerar com K > 0.
    """
    if a1 <= 0:
        return False
    k_crit = -a0 / b            # valor de K que zeraria (a0 + K b)
    return k_crit > 0


def compute_root_locus(b, a1, a0, k_values):
    """Calcula os polos de malha fechada para cada K (LGR) com numpy."""
    return np.array([np.roots(proportional_closed_loop_poly(b, a1, a0, k))
                     for k in k_values])


# ============================================================
# PARTE C - ZIEGLER-NICHOLS, P E PI
# ============================================================
def build_ziegler_nichols_table():
    """Tabela clássica de Ziegler-Nichols (forma ISA) - oscilação sustentada."""
    rows = [
        ("P",   "0,50 Ku", "-",      "-"),
        ("PI",  "0,45 Ku", "Pu/1,2", "-"),
        ("PID", "0,60 Ku", "Pu/2",   "Pu/8"),
    ]
    return pd.DataFrame(rows, columns=["Controlador", "Kc", "Ti", "Td"])


def build_p_controller(kp):
    """C_P(s) = Kp."""
    return ct.tf([kp], [1])


def build_pi_controller(kp, ki):
    """C_PI(s) = (Kp s + Ki) / s."""
    return ct.tf([kp, ki], [1, 0])


def build_pid_controller(kp, ki, kd):
    """C_PID(s) = (Kd s^2 + Kp s + Ki) / s."""
    return ct.tf([kd, kp, ki], [1, 0])


def build_closed_loop(controller, plant):
    """Malha fechada com realimentação unitária negativa: CG / (1 + CG)."""
    return ct.feedback(controller * plant, 1)


def simulate_step(system, t):
    """Resposta ao degrau unitário do sistema."""
    t_out, y = ct.step_response(system, T=t)
    return t_out, np.squeeze(y)


def compute_overshoot(y, y_final):
    """Sobressinal percentual em relação ao valor final."""
    return max(0.0, (np.max(y) - y_final) / abs(y_final) * 100)


def compute_settling_time(t, y, y_final, tol=0.02):
    """Tempo de acomodação na faixa de 2 % (inf se não acomodar no horizonte)."""
    outside = np.where(np.abs(y - y_final) > tol * abs(y_final))[0]
    if len(outside) == 0:
        return 0.0
    if outside[-1] >= len(t) - 1:
        return np.inf
    return t[outside[-1] + 1]


def compute_rise_time(t, y, y_final):
    """Tempo de subida de 10 % a 90 % do valor final."""
    idx10 = np.argmax(y >= 0.1 * y_final)
    idx90 = np.argmax(y >= 0.9 * y_final)
    if y[idx90] < 0.9 * y_final:
        return np.nan
    return t[idx90] - t[idx10]


def compute_steady_state_error(y_final):
    """Erro em regime permanente para referência em degrau unitário."""
    return 1.0 - y_final


def compute_metrics(closed_loop, t):
    """Agrupa os índices de desempenho de um sistema em malha fechada."""
    t_out, y = simulate_step(closed_loop, t)
    y_final = float(ct.dcgain(closed_loop))
    return {
        "t": t_out,
        "y": y,
        "y_final": y_final,
        "Mp": compute_overshoot(y, y_final),
        "ts": compute_settling_time(t_out, y, y_final),
        "tr": compute_rise_time(t_out, y, y_final),
        "ess": compute_steady_state_error(y_final),
        "poles": ct.poles(closed_loop),
    }


def build_p_sweep_table(plant, gains, t):
    """Tabela da varredura de Kp para o controlador P."""
    rows = []
    for kp in gains:
        m = compute_metrics(build_closed_loop(build_p_controller(kp), plant), t)
        rows.append((kp, m["Mp"], finite_or_text(m["ts"]),
                     finite_or_text(m["tr"], "n/d"), m["ess"]))
    return pd.DataFrame(rows, columns=["Kp", "Mp [%]", "ts [s]", "tr [s]", "ess"])


# ============================================================
# PARTE D - PROJETO PID POR ALOCAÇÃO DE POLOS
# ============================================================
def compute_zeta_min(mp_max):
    """Limite inferior de zeta_d a partir de Mp < mp_max."""
    ln = abs(np.log(mp_max))
    return ln / np.sqrt(np.pi ** 2 + ln ** 2)


def compute_sigma_min(ts_max):
    """Limite inferior de zeta_d * omega_n,d a partir de ts <= ts_max (2 %)."""
    return 4.0 / ts_max


def compute_dominant_poles(zeta_d, omega_d):
    """Polos dominantes s1,2 = -zeta*w ± j w sqrt(1 - zeta^2)."""
    wd = omega_d * np.sqrt(1 - zeta_d ** 2)
    sigma = zeta_d * omega_d
    return complex(-sigma, wd), complex(-sigma, -wd)


def compute_desired_polynomial(zeta_d, omega_d, alpha):
    """Coeficientes [1, d2, d1, d0] de (s^2 + 2 zeta w s + w^2)(s + alpha)."""
    return np.polymul([1, 2 * zeta_d * omega_d, omega_d ** 2], [1, alpha])


def build_linear_system(b, a1, a0, d2, d1, d0):
    """Monta A x = q com x = [Kp, Ki, Kd]^T."""
    A = np.array([[0, 0, b],
                  [b, 0, 0],
                  [0, b, 0]], dtype=float)
    q = np.array([d2 - a1, d1 - a0, d0], dtype=float)
    return A, q


def solve_pid_gains(A, q):
    """Resolve o sistema linear A x = q e retorna (Kp, Ki, Kd)."""
    kp, ki, kd = np.linalg.solve(A, q)
    return kp, ki, kd


def closed_loop_polynomial(b, a1, a0, kp, ki, kd):
    """P(s) = s^3 + (a1 + b Kd) s^2 + (a0 + b Kp) s + b Ki."""
    return [1.0, a1 + b * kd, a0 + b * kp, b * ki]


def design_pid(b, a1, a0):
    """Executa todo o projeto por alocação de polos e devolve um dicionário."""
    s1, s2 = compute_dominant_poles(ZETA_D, OMEGA_D)
    s3 = complex(-ALPHA, 0)
    pd_poly = compute_desired_polynomial(ZETA_D, OMEGA_D, ALPHA)
    d2, d1, d0 = pd_poly[1], pd_poly[2], pd_poly[3]
    A, q = build_linear_system(b, a1, a0, d2, d1, d0)
    kp, ki, kd = solve_pid_gains(A, q)
    p_cl = closed_loop_polynomial(b, a1, a0, kp, ki, kd)
    return {
        "zeta_min": compute_zeta_min(MP_MAX),
        "sigma_min": compute_sigma_min(TS_MAX),
        "desired_poles": [s1, s2, s3],
        "d": (d2, d1, d0),
        "A": A, "q": q,
        "gains": (kp, ki, kd),
        "p_cl": p_cl,
        "calc_poles": np.roots(p_cl),
    }


def build_design_table(design):
    """Tabela com especificações, polos escolhidos, Pd(s), ganhos e P(s)."""
    s1, s2, s3 = design["desired_poles"]
    d2, d1, d0 = design["d"]
    kp, ki, kd = design["gains"]
    p_cl = design["p_cl"]
    rows = [
        ("zeta_d mínimo (Mp < 30%)", design["zeta_min"]),
        ("zeta_d * wn_d mínimo (ts <= 3 s)", design["sigma_min"]),
        ("zeta_d escolhido", ZETA_D),
        ("wn_d escolhido [rad/s]", OMEGA_D),
        ("alpha escolhido", ALPHA),
        ("zeta_d * wn_d", ZETA_D * OMEGA_D),
        ("s1 (real)", s1.real), ("s1 (imag)", s1.imag),
        ("s2 (real)", s2.real), ("s2 (imag)", s2.imag),
        ("s3", s3.real),
        ("d2", d2), ("d1", d1), ("d0", d0),
        ("Kp", kp), ("Ki", ki), ("Kd", kd),
        ("P(s): coef. s^2", p_cl[1]), ("P(s): coef. s^1", p_cl[2]),
        ("P(s): coef. s^0", p_cl[3]),
    ]
    return pd.DataFrame(rows, columns=["Item", "Valor"])


def build_linear_system_table(design):
    """Tabela da matriz A e do vetor q do sistema linear."""
    df = pd.DataFrame(design["A"], columns=["A: Kp", "A: Ki", "A: Kd"])
    df["q"] = design["q"]
    df.insert(0, "Equação", ["a1 + b Kd = d2", "a0 + b Kp = d1", "b Ki = d0"])
    return df


def build_pole_comparison_table(design):
    """Polos calculados (raízes de P(s)) versus polos desejados."""
    calc = sorted(design["calc_poles"], key=lambda p: (p.real, p.imag))
    want = sorted(design["desired_poles"], key=lambda p: (p.real, p.imag))
    rows = [(f"Polo {i + 1}", w.real, w.imag, c.real, c.imag)
            for i, (w, c) in enumerate(zip(want, calc))]
    return pd.DataFrame(rows, columns=["Polo", "Desejado (real)",
                                       "Desejado (imag)", "Calculado (real)",
                                       "Calculado (imag)"])


# ============================================================
# TABELA COMPARATIVA E REQUISITOS
# ============================================================
def build_comparison_table(results):
    """Tabela de ganhos e índices dos controladores P, PI e PID."""
    rows = []
    for name, ((kp, ki, kd), m) in results.items():
        rows.append((name, kp, ki, kd, m["Mp"], finite_or_text(m["ts"]),
                     finite_or_text(m["tr"], "n/d"), m["ess"],
                     format_complex_list(m["poles"])))
    return pd.DataFrame(rows, columns=["Controlador", "Kp", "Ki", "Kd", "Mp [%]",
                                       "ts [s]", "tr [s]", "ess",
                                       "Polos de malha fechada"])


def build_requirements_table(metrics):
    """Verificação explícita dos requisitos de desempenho do PID."""
    rows = [
        ("Mp [%]", metrics["Mp"], f"< {MP_MAX * 100:.0f}",
         "Sim" if metrics["Mp"] < MP_MAX * 100 else "Não"),
        ("ts (2%) [s]", finite_or_text(metrics["ts"]), f"<= {TS_MAX}",
         "Sim" if metrics["ts"] <= TS_MAX else "Não"),
    ]
    return pd.DataFrame(rows, columns=["Requisito", "Obtido", "Limite", "Atende"])


# ============================================================
# GRÁFICOS
# ============================================================
def plot_all(plant_resp, locus_data, results, t):
    """Cria uma única figura com os 3 gráficos principais e a devolve."""
    fig, axs = plt.subplots(1, 3, figsize=(17, 5))

    # --- Resposta ao degrau da planta ---
    ax = axs[0]
    ax.plot(plant_resp[0], plant_resp[1], lw=2, label="G(s)")
    ax.axhline(1, color="k", ls="--", lw=0.8, label="Referência")
    ax.set_title("Resposta ao degrau da planta (malha aberta)")
    ax.set_xlabel("Tempo (s)")
    ax.set_ylabel("Amplitude")
    ax.set_xlim(0, 3)
    ax.grid(True)
    ax.legend()

    # --- Lugar geométrico das raízes ---
    ax = axs[1]
    _, roots, open_poles = locus_data
    ax.plot(roots.real, roots.imag, ".", ms=2, color="tab:blue")
    ax.plot(open_poles.real, open_poles.imag, "x", color="r", ms=10, mew=2,
            label="Polos de G(s)")
    ax.axvline(0, color="k", lw=0.8)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_title("Lugar geométrico das raízes (controlador P)")
    ax.set_xlabel("Eixo real")
    ax.set_ylabel("Eixo imaginário")
    ax.grid(True)
    ax.legend()

    # --- Comparação P, PI, PID ---
    ax = axs[2]
    ax.plot(t, np.ones_like(t), "k--", lw=1, label="Referência")
    for name, (_, m) in results.items():
        ax.plot(m["t"], m["y"], lw=2, label=name)
    ax.set_title("Respostas ao degrau em malha fechada")
    ax.set_xlabel("Tempo (s)")
    ax.set_ylabel("Amplitude")
    ax.set_xlim(0, 6)
    ax.grid(True)
    ax.legend()

    fig.tight_layout()
    return fig


# ============================================================
# PROGRAMA PRINCIPAL
# ============================================================
def main():
    t = np.linspace(0, T_FINAL, N_POINTS)
    sheets = {}   # {aba: [(título, DataFrame), ...]} para o Excel

    # ---------------- Parte A ----------------
    kf = compute_kf(R3, R4)
    wn = compute_wn(R1, R2, C1, C2)
    fn = compute_fn(wn)
    zeta = compute_zeta(R1, R2, C1, C2, kf, wn)
    b, a1, a0 = compute_plant_coefficients(kf, wn, zeta)
    plant = build_plant(b, a1, a0)
    dc_gain = float(ct.dcgain(plant))

    params_df = build_parameters_table(kf, wn, fn, zeta, b, a1, a0, dc_gain)
    gs_text = format_plant_string(b, a1, a0)
    pz_df = build_poles_zeros_table(plant)

    print_section("PARTE A - MODELAGEM DO FILTRO SALLEN-KEY")
    print_table("Parâmetros do circuito e coeficientes", params_df)
    print(f"\n{gs_text}")
    print_table("Polos e zeros de G(s)", pz_df)

    sheets["Parte A"] = [
        ("Parâmetros do circuito e coeficientes de G(s)", params_df),
        ("Função de transferência", pd.DataFrame({"G(s)": [gs_text]})),
        ("Polos e zeros", pz_df),
    ]
    plant_resp = simulate_step(plant, t)

    # ---------------- Parte B ----------------
    print_section("PARTE B - ESTABILIDADE (ROUTH-HURWITZ)")
    routh_tables = []
    for coeffs, title in [
        ([1.0, a1, a0], "Malha aberta: s^2 + a1 s + a0"),
        (proportional_closed_loop_poly(b, a1, a0, 1.0),
         "Malha fechada com P, K = 1: s^2 + a1 s + (a0 + K b)"),
    ]:
        title, df, changes = build_routh_dataframe(coeffs, title)
        print_table(f"Tabela de Routh - {title}", df)
        print(f"Mudanças de sinal na 1ª coluna: {changes}")
        routh_tables.append((f"Tabela de Routh - {title}", df))
        routh_tables.append(("Mudanças de sinal na 1ª coluna",
                             pd.DataFrame({"Valor": [changes]})))

    ku_exists = ultimate_gain_exists(b, a1, a0)
    ku_df = pd.DataFrame({
        "Item": ["Polinômio característico (malha fechada, P)",
                 "Ganho crítico Ku finito (> 0) existe?"],
        "Valor": [f"s^2 + {a1:.4f} s + ({a0:.4f} + {b:.4f} K)",
                  "Sim" if ku_exists else "Não"],
    })
    print_table("Ganho crítico", ku_df)
    sheets["Parte B"] = routh_tables + [("Ganho crítico", ku_df)]

    k_values = np.linspace(0, 20, 2000)
    locus_data = (k_values, compute_root_locus(b, a1, a0, k_values).flatten(),
                  ct.poles(plant))

    # ---------------- Parte C ----------------
    print_section("PARTE C - ZIEGLER-NICHOLS E CONTROLADORES P / PI")
    zn_df = build_ziegler_nichols_table()
    sweep_df = build_p_sweep_table(plant, KP_SWEEP, t)
    print_table("Tabela de Ziegler-Nichols (oscilação sustentada, ISA)", zn_df)
    print_table("Varredura do controlador P", sweep_df)
    sheets["Parte C"] = [
        ("Tabela de Ziegler-Nichols (oscilação sustentada, ISA)", zn_df),
        ("Varredura do controlador P", sweep_df),
    ]

    # ---------------- Parte D ----------------
    print_section("PARTE D - PROJETO PID POR ALOCAÇÃO DE POLOS")
    design = design_pid(b, a1, a0)
    kp_pid, ki_pid, kd_pid = design["gains"]
    design_df = build_design_table(design)
    system_df = build_linear_system_table(design)
    poles_df = build_pole_comparison_table(design)
    title, routh_pid_df, changes = build_routh_dataframe(
        design["p_cl"], "Malha fechada com PID: P(s) cúbico")
    print_table("Especificações, polos, Pd(s), ganhos e P(s)", design_df)
    print_table("Sistema linear A x = q (x = [Kp, Ki, Kd])", system_df)
    print_table(f"Tabela de Routh - {title}", routh_pid_df)
    print(f"Mudanças de sinal na 1ª coluna: {changes}")
    print_table("Polos desejados x calculados", poles_df)
    sheets["Parte D"] = [
        ("Especificações, polos, Pd(s), ganhos e P(s)", design_df),
        ("Sistema linear A x = q (x = [Kp, Ki, Kd])", system_df),
        (f"Tabela de Routh - {title}", routh_pid_df),
        ("Mudanças de sinal na 1ª coluna", pd.DataFrame({"Valor": [changes]})),
        ("Polos desejados x calculados", poles_df),
    ]

    # ---------------- Comparação P / PI / PID ----------------
    results = {
        "P":   ((KP_P, 0.0, 0.0),
                compute_metrics(build_closed_loop(build_p_controller(KP_P), plant), t)),
        "PI":  ((KP_PI, KI_PI, 0.0),
                compute_metrics(build_closed_loop(build_pi_controller(KP_PI, KI_PI), plant), t)),
        "PID": ((kp_pid, ki_pid, kd_pid),
                compute_metrics(build_closed_loop(
                    build_pid_controller(kp_pid, ki_pid, kd_pid), plant), t)),
    }
    print_section("COMPARAÇÃO P / PI / PID")
    comp_df = build_comparison_table(results)
    req_df = build_requirements_table(results["PID"][1])
    print_table("Ganhos, índices e polos de malha fechada", comp_df)
    print_table("Verificação dos requisitos do PID", req_df)
    sheets["Comparação"] = [
        ("Ganhos, índices e polos de malha fechada", comp_df),
        ("Verificação dos requisitos do PID", req_df),
    ]

    # ---------------- Salvamento em disco ----------------
    out_dir = create_output_dir()
    index = next_output_index(out_dir)
    xlsx_path = out_dir / f"{FILE_PREFIX}{index}.xlsx"
    png_path = out_dir / f"{FILE_PREFIX}{index}.png"

    fig = plot_all(plant_resp, locus_data, results, t)
    save_excel(sheets, xlsx_path)
    fig.savefig(png_path, dpi=200, bbox_inches="tight")
    print_section("ARQUIVOS SALVOS")
    print(f"Excel : {xlsx_path}")
    print(f"Figura: {png_path}")

    plt.show()


if __name__ == "__main__":
    main()