import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report

def carregar_dataset():
    # Aqui, exemplo simples usando sklearn para carregar dataset de dígitos
    from sklearn.datasets import load_digits
    dados = load_digits()
    X = dados.images
    y = dados.target
    return X, y


def preparar_dados(X, y, test_size=0.3, random_state=42):
    # X já está no formato (n_samples, height, width, channels)
    n_samples, altura, largura, canais = X.shape

    # Achatar para aplicar scaler, só que scaler deve ser aplicado em cada pixel,
    # então vamos aplicar scaler pixel a pixel, por isso remodelamos para 2D
    X_reshape = X.reshape(n_samples, -1)  # (n_samples, altura*largura*canais)

    scaler = StandardScaler()
    X_norm = scaler.fit_transform(X_reshape)

    # Voltar para a forma 4D
    X_norm = X_norm.reshape(n_samples, altura, largura, canais)

    # Dividir treino e teste
    X_train, X_test, y_train, y_test = train_test_split(
        X_norm, y, test_size=test_size, random_state=random_state)

    return X_train, X_test, y_train, y_test
    return X_train, X_test, y_train, y_test

def avaliar_modelo(y_true, y_pred):
    print("Acurácia:", accuracy_score(y_true, y_pred))
    print("\nRelatório de Classificação:\n", classification_report(y_true, y_pred))
