# Estudar o ML Zoomcamp offline (MacBook, viagem de 22/12)

**Objetivo:** no avião, sem internet, conseguir ler as aulas, rodar os notebooks dos módulos 1 a 6 e adiantar o capstone.

Tudo dos passos 1 e 2 precisa de internet: **fazer em casa, antes de terça.**

---

## 1. Preparar o MacBook

### Instalar (o que ainda não tiver)

```bash
# Homebrew, se não tiver: https://brew.sh
brew install uv libomp git
```

`libomp` é necessário para o XGBoost no Mac.

### Baixar os dois repositórios, um ao lado do outro

As duas pastas precisam ficar **dentro da mesma pasta**: o Jupyter do passo 3 usa o ambiente do capstone pelo caminho `../coupon-acceptance-prediction`.

```bash
mkdir -p ~/Documents/"DataTalks - Courses"
cd ~/Documents/"DataTalks - Courses"
git clone https://github.com/TRosetti/coupon-acceptance-prediction.git
git clone https://github.com/DataTalksClub/machine-learning-zoomcamp.git
cd coupon-acceptance-prediction
uv sync
cd ..
```

Se alguma das pastas já existir no MacBook, entrar nela e rodar `git pull` em vez de `git clone`.

### Baixar os datasets das aulas (uns 12 MB)

Os dados das aulas não vêm no repositório do curso. Os notebooks baixam na hora, o que não funciona no avião. Este bloco salva cada arquivo na pasta onde o notebook procura:

```bash
cd ~/Documents/"DataTalks - Courses"/machine-learning-zoomcamp
B=https://raw.githubusercontent.com/alexeygrigorev/mlbookcamp-code/master
CHURN=$B/chapter-03-churn-prediction/WA_Fn-UseC_-Telco-Customer-Churn.csv
curl -L -o 01-intro/data.csv $B/chapter-02-car-price/data.csv
curl -L -o 02-regression/data.csv $B/chapter-02-car-price/data.csv
curl -L -o 03-classification/data-week-3.csv $CHURN
curl -L -o 03-classification/AB_NYC_2019.csv https://raw.githubusercontent.com/alexeygrigorev/datasets/master/AB_NYC_2019.csv
curl -L -o 04-evaluation/data-week-3.csv $CHURN
curl -L -o 05-deployment/workshop/WA_Fn-UseC_-Telco-Customer-Churn.csv $CHURN
curl -L -o 06-trees/CreditScoring.csv $B/chapter-06-trees/CreditScoring.csv
```

Os dados das lições de casa de 2026 já vêm no repositório, em `cohorts/2026/data/`.

Esses arquivos aparecem como "novos" no `git status` da pasta do curso. É normal e não atrapalha.

---

## 2. Testar com o Wi-Fi desligado (ainda em casa)

- [ ] Desligar o Wi-Fi
- [ ] Abrir o Jupyter (comando do passo 3)
- [ ] Abrir `02-regression/notebook.ipynb` e rodar as células até `df = pd.read_csv('data.csv')`, pulando a do `!wget`
- [ ] Se a tabela aparecer, está pronto. Religar o Wi-Fi.

---

## 3. No avião

### Abrir o Jupyter

```bash
cd ~/Documents/"DataTalks - Courses"/machine-learning-zoomcamp
uv run --offline --project ../coupon-acceptance-prediction jupyter notebook
```

Abre no navegador, em `localhost`, sem precisar de internet. O ambiente do capstone já tem tudo o que os módulos 1 a 6 usam: pandas, scikit-learn, XGBoost, matplotlib, seaborn, FastAPI.

### Ler as aulas

As aulas de 2026 estão **escritas por completo** no repositório, com o código e as imagens salvos localmente. Os módulos 1 a 6 somam umas 67 mil palavras.

- Cada módulo é uma pasta (`01-intro`, `02-regression`, …), e cada aula é um `.md` numerado (`01-…`, `02-…`)
- No VS Code: abrir a aula e usar **Cmd+Shift+V** para ver formatada
- **Os vídeos não funcionam offline**, a não ser com YouTube Premium, baixados antes no iPhone ou iPad

### Ajustes nos notebooks sem internet

| Onde | O que fazer |
|---|---|
| Qualquer célula com `!wget`, `!pip install` ou `!git clone` | Pular: os arquivos já estão lá |
| `04-evaluation/notebook.ipynb` | Apagar `from tqdm.auto import tqdm` e trocar `tqdm([0.001, 0.01, ...])` pela lista pura. O `tqdm` só desenha uma barra de progresso e não está instalado |
| `06-trees/notebook.ipynb` | Trocar `pd.read_csv(data)` por `pd.read_csv('CreditScoring.csv')`, porque `data` é um link da internet |
| Workshop do módulo 5 (`workshop-uv-fastapi.ipynb` e `train.py`) | Trocar `pd.read_csv(data_url)` por `pd.read_csv('WA_Fn-UseC_-Telco-Customer-Churn.csv')` |

### O que estudar

- **Aulas:** o módulo em que eu estiver. O plano é terminar os módulos 1 a 4 até 22/12; o módulo 6 é a reserva.
- **Capstone:** o dataset e o ambiente já estão neste repositório, então dá para adiantar a preparação dos dados e a EDA no avião (`uv run jupyter notebook` de dentro da pasta `coupon-acceptance-prediction`). Lembrar do `git push` quando tiver internet de novo.

---

## O que não dá para fazer offline

- **Docker (módulo 5 e capstone):** o primeiro `docker build` baixa as imagens base. O serviço FastAPI em si roda offline com `uv run`.
- **Módulos 8 e 9 (deep learning):** precisam do TensorFlow, de um dataset de imagens de 100 MB e de pesos de modelo que baixam na primeira execução. Preparar com internet, na Irlanda.
- **Módulo 10 (Kubernetes):** o `kind` baixa as imagens do cluster na primeira vez.
