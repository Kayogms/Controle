"""
Trabalho vivencial - Controle Clássico: Filtro Sallen-Key e projeto PID.

Script auxiliar: calcula e exibe apenas os resultados (terminal + janela gráfica).

Bibliotecas: numpy, matplotlib, python-control (import control).
"""

import numpy as np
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


def print_part_a(kf, wn, fn, zeta, b, a1, a0, plant):
    """Imprime os parâmetros do circuito, G(s), polos, zeros e ganho DC."""
    print("=" * 66)
    print("PARTE A - MODELAGEM DO FILTRO SALLEN-KEY")
    print("=" * 66)
    print(f"Kf    = {kf:.6f}")
    print(f"wn    = {wn:.6f} rad/s")
    print(f"fn    = {fn:.6f} Hz")
    print(f"zeta  = {zeta:.6f}")
    print(f"b     = {b:.6f}")
    print(f"a1    = {a1:.6f}")
    print(f"a0    = {a0:.6f}")
    print(f"\nG(s) = {b:.4f} / (s^2 + {a1:.4f} s + {a0:.4f})")
    print("\nFunção de transferência (python-control):")
    print(plant)
    print(f"Polos     : {np.round(ct.poles(plant), 6)}")
    print(f"Zeros     : {ct.zeros(plant) if len(ct.zeros(plant)) else 'nenhum'}")
    print(f"Ganho DC  : {ct.dcgain(plant):.6f}")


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


def print_routh(coeffs, title):
    """Imprime a tabela de Routh e a contagem de mudanças de sinal."""
    table = routh_table(coeffs)
    n = len(coeffs) - 1
    print(f"\nTabela de Routh - {title}")
    for i in range(n + 1):
        row = "  ".join(f"{v:14.6f}" for v in table[i])
        print(f"  s^{n - i}: {row}")
    first_col = table[:, 0]
    changes = int(np.sum(np.sign(first_col[:-1]) != np.sign(first_col[1:])))
    print(f"  Mudanças de sinal na 1ª coluna: {changes}")


def proportional_closed_loop_poly(b, a1, a0, k):
    """Polinômio característico de 1 + K G(s) = 0: s^2 + a1 s + (a0 + K b)."""
    return [1.0, a1, a0 + k * b]


def ultimate_gain_exists(b, a1, a0):
    """
    Verifica se existe Ku > 0 finito: a condição de Routh para
    s^2 + a1 s + (a0 + K b) exige a1 > 0 e (a0 + K b) > 0.
    Existe Ku finito somente se o 1º elemento de alguma linha puder zerar.
    """
    if a1 <= 0:
        return False
    k_crit = -a0 / b            # valor de K que zeraria (a0 + K b)
    return k_crit > 0


def print_part_b(b, a1, a0):
    """Imprime Routh em malha aberta e em malha fechada (controlador P)."""
    print("\n" + "=" * 66)
    print("PARTE B - ESTABILIDADE (ROUTH-HURWITZ)")
    print("=" * 66)
    print_routh([1.0, a1, a0], "malha aberta: s^2 + a1 s + a0")
    print_routh(proportional_closed_loop_poly(b, a1, a0, 1.0),
                "malha fechada com K = 1: s^2 + a1 s + (a0 + K b)")
    print(f"\nPolinômio característico (malha fechada, P): "
          f"s^2 + {a1:.4f} s + ({a0:.4f} + {b:.4f} K)")
    print(f"Ganho crítico Ku finito (> 0) existe? {ultimate_gain_exists(b, a1, a0)}")


def compute_root_locus(b, a1, a0, k_values):
    """Calcula os polos de malha fechada para cada K (LGR) com numpy."""
    return np.array([np.roots(proportional_closed_loop_poly(b, a1, a0, k))
                     for k in k_values])


# ============================================================
# PARTE C - ZIEGLER-NICHOLS, P E PI
# ============================================================
def print_ziegler_nichols_table():
    """Imprime a tabela clássica de Ziegler-Nichols (forma ISA)."""
    print("\n" + "=" * 66)
    print("PARTE C - TABELA DE ZIEGLER-NICHOLS (OSCILAÇÃO SUSTENTADA, ISA)")
    print("=" * 66)
    print(f"{'Controlador':<14}{'Kc':<12}{'Ti':<12}{'Td':<12}")
    print("-" * 50)
    print(f"{'P':<14}{'0,50 Ku':<12}{'-':<12}{'-':<12}")
    print(f"{'PI':<14}{'0,45 Ku':<12}{'Pu/1,2':<12}{'-':<12}")
    print(f"{'PID':<14}{'0,60 Ku':<12}{'Pu/2':<12}{'Pu/8':<12}")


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


def print_p_sweep(plant, gains, t):
    """Imprime a varredura de Kp para o controlador P."""
    print("\nVarredura do controlador P")
    print(f"{'Kp':>8}{'Mp [%]':>10}{'ts [s]':>10}{'tr [s]':>10}{'ess':>10}")
    for kp in gains:
        m = compute_metrics(build_closed_loop(build_p_controller(kp), plant), t)
        print(f"{kp:>8.3f}{m['Mp']:>10.2f}{m['ts']:>10.3f}{m['tr']:>10.4f}{m['ess']:>10.4f}")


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
    poly = np.polymul([1, 2 * zeta_d * omega_d, omega_d ** 2], [1, alpha])
    return poly


def build_linear_system(b, a1, a0, d2, d1, d0):
    """Monta A x = q com x = [Kp, Ki, Kd]^T."""
    A = np.array([[0, 0, b],
                  [b, 0, 0],
                  [0, b, 0]], dtype=float)
    q = np.array([d2 - a1, d1 - a0, d0], dtype=float)
    return A, q


def solve_pid_gains(A, q):
    """Resolve o sistema linear e retorna (Kp, Ki, Kd)."""
    # A relaciona (Kd, Kp, Ki) às linhas 1, 2, 3; solução direta com numpy
    kp, ki, kd = np.linalg.solve(A, q)
    return kp, ki, kd


def closed_loop_polynomial(b, a1, a0, kp, ki, kd):
    """P(s) = s^3 + (a1 + b Kd) s^2 + (a0 + b Kp) s + b Ki."""
    return [1.0, a1 + b * kd, a0 + b * kp, b * ki]


def print_part_d(b, a1, a0):
    """Executa e imprime todo o projeto PID. Retorna o dicionário de resultados."""
    print("\n" + "=" * 66)
    print("PARTE D - PROJETO PID POR ALOCAÇÃO DE POLOS")
    print("=" * 66)

    zeta_min = compute_zeta_min(MP_MAX)
    sigma_min = compute_sigma_min(TS_MAX)
    print(f"zeta_d mínimo (Mp < {MP_MAX*100:.0f}%)       : {zeta_min:.6f}")
    print(f"zeta_d * wn_d mínimo (ts <= {TS_MAX} s)  : {sigma_min:.6f}")

    s1, s2 = compute_dominant_poles(ZETA_D, OMEGA_D)
    print(f"\nEscolha: zeta_d = {ZETA_D}, wn_d = {OMEGA_D} rad/s, alpha = {ALPHA:.4f}")
    print(f"zeta_d * wn_d = {ZETA_D*OMEGA_D:.4f}")
    print(f"s1 = {s1:.6f}")
    print(f"s2 = {s2:.6f}")
    print(f"s3 = {-ALPHA:.6f}")

    pd = compute_desired_polynomial(ZETA_D, OMEGA_D, ALPHA)
    d2, d1, d0 = pd[1], pd[2], pd[3]
    print(f"\nPd(s) = s^3 + {d2:.6f} s^2 + {d1:.6f} s + {d0:.6f}")
    print(f"d2 = {d2:.6f}\nd1 = {d1:.6f}\nd0 = {d0:.6f}")

    A, q = build_linear_system(b, a1, a0, d2, d1, d0)
    print("\nMatriz A:")
    print(A)
    print("Vetor q = [d2 - a1, d1 - a0, d0]:")
    print(q)

    kp, ki, kd = solve_pid_gains(A, q)
    print(f"\nKp = {kp:.6f}\nKi = {ki:.6f}\nKd = {kd:.6f}")

    p_cl = closed_loop_polynomial(b, a1, a0, kp, ki, kd)
    print(f"\nP(s) = s^3 + {p_cl[1]:.6f} s^2 + {p_cl[2]:.6f} s + {p_cl[3]:.6f}")
    print_routh(p_cl, "malha fechada com PID")
    print(f"\nPolos calculados (raízes de P(s)): {np.round(np.roots(p_cl), 6)}")
    print(f"Polos desejados                   : {np.round([s1, s2, -ALPHA], 6)}")

    return kp, ki, kd


# ============================================================
# TABELA COMPARATIVA E GRÁFICOS
# ============================================================
def print_comparison_table(results):
    """Imprime a tabela de ganhos e índices dos controladores P, PI e PID."""
    print("\n" + "=" * 66)
    print("COMPARAÇÃO P / PI / PID")
    print("=" * 66)
    print(f"{'Ctrl':<6}{'Kp':>9}{'Ki':>10}{'Kd':>9}{'Mp[%]':>9}{'ts[s]':>9}"
          f"{'tr[s]':>9}{'ess':>10}")
    for name, (gains, m) in results.items():
        kp, ki, kd = gains
        print(f"{name:<6}{kp:>9.4f}{ki:>10.4f}{kd:>9.4f}{m['Mp']:>9.2f}"
              f"{m['ts']:>9.3f}{m['tr']:>9.4f}{m['ess']:>10.4f}")
    print("\nPolos de malha fechada:")
    for name, (_, m) in results.items():
        print(f"  {name:<4}: {np.round(m['poles'], 6)}")
    kp, ki, kd = results["PID"][0]
    m = results["PID"][1]
    print(f"\nRequisitos do PID: Mp = {m['Mp']:.2f}% (< {MP_MAX*100:.0f}%) -> "
          f"{m['Mp'] < MP_MAX*100}; ts = {m['ts']:.3f} s (<= {TS_MAX} s) -> "
          f"{m['ts'] <= TS_MAX}")


def plot_all(plant_resp, locus_data, results, t):
    """Cria uma única janela com os 3 gráficos principais."""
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
    k_values, roots, open_poles = locus_data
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


# ============================================================
# PROGRAMA PRINCIPAL
# ============================================================
def main():
    t = np.linspace(0, T_FINAL, N_POINTS)

    # Parte A
    kf = compute_kf(R3, R4)
    wn = compute_wn(R1, R2, C1, C2)
    fn = compute_fn(wn)
    zeta = compute_zeta(R1, R2, C1, C2, kf, wn)
    b, a1, a0 = compute_plant_coefficients(kf, wn, zeta)
    plant = build_plant(b, a1, a0)
    print_part_a(kf, wn, fn, zeta, b, a1, a0, plant)
    plant_resp = simulate_step(plant, t)

    # Parte B
    print_part_b(b, a1, a0)
    k_values = np.linspace(0, 20, 2000)
    locus_data = (k_values, compute_root_locus(b, a1, a0, k_values).flatten(),
                  ct.poles(plant))

    # Parte C
    print_ziegler_nichols_table()
    print_p_sweep(plant, KP_SWEEP, t)

    # Parte D
    kp_pid, ki_pid, kd_pid = print_part_d(b, a1, a0)

    # Comparação P / PI / PID
    results = {
        "P":   ((KP_P, 0.0, 0.0),
                compute_metrics(build_closed_loop(build_p_controller(KP_P), plant), t)),
        "PI":  ((KP_PI, KI_PI, 0.0),
                compute_metrics(build_closed_loop(build_pi_controller(KP_PI, KI_PI), plant), t)),
        "PID": ((kp_pid, ki_pid, kd_pid),
                compute_metrics(build_closed_loop(
                    build_pid_controller(kp_pid, ki_pid, kd_pid), plant), t)),
    }
    print_comparison_table(results)

    # Gráficos
    plot_all(plant_resp, locus_data, results, t)
    plt.show()


if __name__ == "__main__":
    main()