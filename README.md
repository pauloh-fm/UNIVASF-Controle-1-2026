# Sistemas de Controle I — Modelagem no Espaço de Estados

Este repositório contém a documentação, slides, relatório e códigos de simulação referentes ao seminário e resolução prática dos problemas do **Capítulo 3 (Modelagem no Espaço de Estados)** do livro *Engenharia de Sistemas de Controle* (Norman Nise), para a disciplina de **Sistemas de Controle I** da **UNIVASF** (Engenharia da Computação).

---

## 👥 Equipe
- **Paulo Henrique de Farias Martins**
- **Hellian Sampaio Silva Peixinho**
- **Mateus Junior de Macedo Cavalcanti**

---

## 🎥 Vídeo da Apresentação
- 📺 **Assista no YouTube**: [Seminário e Resolução de Problemas no YouTube](https://www.youtube.com/watch?v=e_tpcXKUYmI)

---

## 📂 Estrutura do Repositório (Onde está cada coisa)

| Arquivo / Pasta | Descrição |
| :--- | :--- |
| 📄 [`Seminário Controles 1 - Cap 3 (1).pdf`](./Semin%C3%A1rio%20Controles%201%20-%20Cap%203%20(1).pdf) | **Slides da Parte Teórica** (Seminário sobre o Capítulo 3 - Espaço de Estados) |
| 📊 [`slides_problema15_completo.pdf`](./slides_problema15_completo.pdf) | **Slides da Parte Prática** (Resolução completa das Questões 15a e 15b) |
| 📝 [`relatorio.pdf`](./relatorio.pdf) | **Relatório Técnico** contendo a fundamentação, deduções algébricas e comparações |
| 💻 [`modelo-problema15a.py`](./modelo-problema15a.py) | **Script Python - Problema 15(a)** (Sistema de 2ª Ordem - Modelagem, Espaço de Estados e Gráficos) |
| 💻 [`modelo-problema15b.py`](./modelo-problema15b.py) | **Script Python - Problema 15(b)** (Sistema de 5ª Ordem - Modelagem, Espaço de Estados e Gráficos) |
| 🖼️ `resposta_degrau_15a.png` | Gráfico da resposta ao degrau gerado para o Problema 15(a) |
| 🖼️ `resposta_degrau_15b.png` | Gráfico da resposta ao degrau gerado para o Problema 15(b) |
| 🛠️ [`template-tcc-latex-univasf`](./template-tcc-latex-univasf) | Código-fonte em LaTeX do relatório no padrão UNIVASF |

---

## 🚀 Como Executar os Scripts

### 1. Pré-requisitos
Certifique-se de ter o **Python 3.8+** instalado.

### 2. Instalar Dependências
Instale as bibliotecas necessárias para cálculos simbólicos, numéricos, de controle e plotagem:

```bash
pip install numpy sympy control scipy matplotlib
```

*(Opcional)* Recomenda-se criar um ambiente virtual:
```bash
python -m venv .venv
source .venv/bin/activate  # Linux / macOS
# ou .venv\Scripts\activate  # Windows
```

### 3. Executar as Simulações

- **Executar a resolução do Problema 15(a):**
  ```bash
  python modelo-problema15a.py
  ```

- **Executar a resolução do Problema 15(b):**
  ```bash
  python modelo-problema15b.py
  ```

Ao executar cada script, o terminal exibirá as matrizes do espaço de estados ($A, B, C, D$), a função de transferência equivalente, os polos do sistema e gerará o gráfico da resposta ao degrau em formato PNG.

