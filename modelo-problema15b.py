"""
Módulo modelo-problema15b.py — Núcleo de Cálculos Matemáticos Puros & Geração do Gráfico Matplotlib
Capítulo 3, Problema 15(b) - Modelagem no Domínio do Tempo (Norman Nise)

Este arquivo contém a lógica matemática, representação no espaço de estados,
dedução algébrica via SymPy, cálculo de polos, simulação numérica e geração do gráfico Matplotlib
com múltiplos painéis (Visão Global, Zoom Inicial e Componente Oscilatória Isolada).
"""

import os
import numpy as np
import sympy as sp
import control as ct
import scipy.signal as signal
import matplotlib.pyplot as plt


def obter_matrizes():
    """
    Retorna as matrizes A, B, C e D do Problema 15(b) como arrays NumPy.
    
    A: (5x5) Matriz de dinâmica interna do sistema
    B: (5x1) Vetor de entrada
    C: (1x5) Vetor de saída
    D: (1x1) Transmissão direta
    """
    A = np.array([
        [ 3.0,  1.0,  0.0,  4.0, -2.0],
        [-3.0,  5.0, -5.0,  2.0, -1.0],
        [ 0.0,  1.0, -1.0,  2.0,  8.0],
        [-7.0,  6.0, -3.0, -4.0,  0.0],
        [-6.0,  0.0,  4.0, -3.0,  1.0]
    ], dtype=float)

    B = np.array([
        [2.0],
        [7.0],
        [8.0],
        [5.0],
        [4.0]
    ], dtype=float)

    C = np.array([[1.0, -2.0, -9.0, 7.0, 6.0]], dtype=float)
    D = np.array([[0.0]], dtype=float)

    # Validação de dimensões
    assert A.shape == (5, 5), f"Dimensão de A incorreta: {A.shape}"
    assert B.shape == (5, 1), f"Dimensão de B incorreta: {B.shape}"
    assert C.shape == (1, 5), f"Dimensão de C incorreta: {C.shape}"
    assert D.shape == (1, 1), f"Dimensão de D incorreta: {D.shape}"

    return A, B, C, D


def criar_sistema_control():
    """
    Cria e retorna o objeto de sistema LTI contínuo (StateSpace) usando Python Control.
    """
    A, B, C, D = obter_matrizes()
    return ct.ss(A, B, C, D)


def obter_funcao_transferencia_simbolica():
    """
    Dedução Simbólica em Laplace:
    Calcula G(s) = C * (s*I - A)^(-1) * B + D utilizando a biblioteca SymPy.

    Retorna:
        G_simbolica: Expressão simplificada de G(s)
        num_exp: Polinômio do numerador expandido
        den_exp: Polinômio do denominador expandido
    """
    s = sp.symbols('s')

    A_mat = sp.Matrix([
        [ 3,  1,  0,  4, -2],
        [-3,  5, -5,  2, -1],
        [ 0,  1, -1,  2,  8],
        [-7,  6, -3, -4,  0],
        [-6,  0,  4, -3,  1]
    ])

    B_mat = sp.Matrix([
        [2],
        [7],
        [8],
        [5],
        [4]
    ])

    C_mat = sp.Matrix([[1, -2, -9, 7, 6]])
    D_mat = sp.Matrix([[0]])

    I = sp.eye(A_mat.rows)

    # Fórmula: G(s) = C * (sI - A)^(-1) * B + D
    sI_minus_A = s * I - A_mat
    sI_minus_A_inv = sI_minus_A.inv()

    G_matriz = C_mat * sI_minus_A_inv * B_mat + D_mat
    G_raw = G_matriz[0]

    # Simplificação e fracionamento de termos
    G_simbolica = sp.cancel(sp.simplify(G_raw))

    numerador, denominador = sp.fraction(G_simbolica)
    num_exp = sp.expand(numerador)
    den_exp = sp.expand(denominador)

    return G_simbolica, num_exp, den_exp


def obter_polos_e_estabilidade():
    """
    Calcula os polos numéricos do sistema (autovalores de A) e classifica a estabilidade.
    """
    A, _, _, _ = obter_matrizes()
    polos = np.linalg.eigvals(A)
    
    polos_ordenados = sorted(polos, key=lambda p: (p.real, p.imag))
    tem_polo_instavel = any(p.real > 1e-6 for p in polos_ordenados)
    estabilidade = "instável" if tem_polo_instavel else "estável"

    justificativa = (
        "O sistema possui 3 polos instáveis no Semiplano Direito (RHP):\n"
        " - Um polo real muito rápido (p_5 = +8.4764) que domina a taxa de crescimento exponencial global (e^(8.4764 t)).\n"
        " - Um par de polos complexos conjugados (p_{3,4} = +2.3064 +/- 5.0273j) que produz oscilações senoidais "
        "com frequência w_d = 5.03 rad/s (período T_d = 1.25 s) com amplitude exponencialmente crescente (e^(2.3064 t))."
        if tem_polo_instavel else
        "Todos os polos possuem parte real estritamente negativa (semiplano esquerdo LHP)."
    )

    return polos_ordenados, estabilidade, justificativa


def simular_modos_decompostos():
    """
    Decompõe analiticamente os modos da resposta ao degrau Y(s) = G(s)/s via resíduos.
    Isola a componente oscilatória dos polos complexos p_{3,4} = +2.3064 +/- 5.0273j.
    """
    num = [-25, -292, 1680, 16282, 31875]
    den = [1, -4, -32, 148, -1153, -4480, 0] # Y(s) = G(s)/s
    
    r, p, k = signal.residue(num, den)

    t_osc = np.linspace(0, 1.5, 1000)
    y_complex = np.zeros_like(t_osc)

    for res, pole in zip(r, p):
        if abs(pole.imag) > 1e-3:
            y_complex += (res * np.exp(pole * t_osc)).real

    return t_osc, y_complex


def gerar_grafico_multiescala(caminho_imagem=None):
    """
    Gera um gráfico com 3 painéis (Visão Global, Zoom Inicial e Componente Oscilatória Isolada).
    """
    if caminho_imagem is None:
        caminho_imagem = os.path.join(os.path.dirname(os.path.abspath(__file__)), "resposta_degrau_15b.png")

    diretorio_destino = os.path.dirname(caminho_imagem)
    if diretorio_destino and not os.path.exists(diretorio_destino):
        os.makedirs(diretorio_destino, exist_ok=True)

    sys_ctrl = criar_sistema_control()

    # 1. Visão Global (t em [0, 1.2s])
    t_global = np.linspace(0, 1.2, 1000)
    _, y_global = ct.step_response(sys_ctrl, timepts=t_global)

    # 2. Zoom Inicial (t em [0, 0.6s])
    t_zoom = np.linspace(0, 0.6, 1000)
    _, y_zoom = ct.step_response(sys_ctrl, timepts=t_zoom)

    # 3. Componente Oscilatória pura dos polos complexos p_{3,4} = +2.3064 +/- 5.0273j
    t_osc, y_osc = simular_modos_decompostos()

    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(10, 9.5), dpi=150, facecolor='white')

    # Painel 1: Global
    ax1.set_facecolor('white')
    ax1.plot(t_global, y_global, color='#dc2626', linewidth=2, label='y(t) - Resposta Total (Polo Dominante Real p = +8.4764)')
    ax1.axhline(0, color='#64748b', linestyle='--', linewidth=1)
    ax1.set_title('Capítulo 3, Problema 15(b) — (Painel A) Visão Global da Trajetória (Divergência Exponencial e^(8.48t))', fontsize=11, fontweight='bold', color='#0f172a', pad=8)
    ax1.set_ylabel('Saída y(t)', fontsize=10, color='#0f172a')
    ax1.grid(True, linestyle=':', alpha=0.6, color='#cbd5e1')
    ax1.legend(loc='lower left', fontsize=9, facecolor='#f8fafc', edgecolor='#cbd5e1')

    # Painel 2: Zoom Inicial
    ax2.set_facecolor('white')
    ax2.plot(t_zoom, y_zoom, color='#2563eb', linewidth=2, label='y(t) - Zoom Inicial (t ∈ [0, 0.6s])')
    ax2.axhline(0, color='#64748b', linestyle='--', linewidth=1)
    ax2.set_title('Capítulo 3, Problema 15(b) — (Painel B) Zoom na Janela Temporal Inicial (t ∈ [0, 0.6s])', fontsize=11, fontweight='bold', color='#0f172a', pad=8)
    ax2.set_ylabel('Saída y(t)', fontsize=10, color='#0f172a')
    ax2.grid(True, linestyle=':', alpha=0.6, color='#cbd5e1')
    ax2.legend(loc='lower left', fontsize=9, facecolor='#f8fafc', edgecolor='#cbd5e1')

    # Painel 3: Componente Oscilatória Purificada
    ax3.set_facecolor('white')
    ax3.plot(t_osc, y_osc, color='#7c3aed', linewidth=2, label='Modo Oscilatório: Polos Complexos RHP p = +2.3064 ± 5.0273j')
    ax3.axhline(0, color='#64748b', linestyle='--', linewidth=1)
    ax3.set_title('Capítulo 3, Problema 15(b) — (Painel C) Componente Oscilatória Isolada (Crescimento Senoidal e^(2.31t)·cos(5.03t))', fontsize=11, fontweight='bold', color='#0f172a', pad=8)
    ax3.set_xlabel('Tempo (s)', fontsize=10, color='#0f172a')
    ax3.set_ylabel('Amplitude Oscilatória', fontsize=10, color='#0f172a')
    ax3.grid(True, linestyle=':', alpha=0.6, color='#cbd5e1')
    ax3.legend(loc='upper left', fontsize=9, facecolor='#f8fafc', edgecolor='#cbd5e1')

    for ax in (ax1, ax2, ax3):
        for spine in ax.spines.values():
            spine.set_color('#cbd5e1')

    plt.tight_layout()
    plt.savefig(caminho_imagem, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"✅ Gráfico Multiescala salvo em: {os.path.abspath(caminho_imagem)}")


if __name__ == "__main__":
    A, B, C, D = obter_matrizes()
    print("=== MATRIZES DO ESPAÇO DE ESTADOS (15b) ===")
    print("A =\n", A)
    print("B =\n", B)
    print("C =\n", C)
    print("D =\n", D)

    G, num, den = obter_funcao_transferencia_simbolica()
    print("\n=== FUNÇÃO DE TRANSFERÊNCIA SIMBÓLICA G(s) ===")
    print("G(s) =", G)
    print("Numerador:", num)
    print("Denominador:", den)

    polos, est, just = obter_polos_e_estabilidade()
    print("\n=== ANÁLISE DE POLOS E ESTABILIDADE ===")
    for idx, p in enumerate(polos, 1):
        sign = "+" if p.imag >= 0 else "-"
        print(f"Polo {idx}: {p.real:.6f} {sign} {abs(p.imag):.6f}j")
    print(f"Estabilidade: {est}")
    print(f"\nExplicação da Visibilidade das Oscilações:\n{just}")

    gerar_grafico_multiescala()
