from modelos import cnn_simples, cnn_media, cnn_complexa
from utils import carregar_dataset, preparar_dados, avaliar_modelo
import numpy as np


def main():
    print("Carregando dataset...")
    X, y = carregar_dataset()

    # Dataset é de imagens 8x8 (dígitos), precisamos reshaper para CNN
    X = X.reshape(-1, 8, 8, 1)  # adiciona canal único para CNN


    X_train, X_test, y_train, y_test = preparar_dados(X, y)

    modelos = {
        "CNN Simples": cnn_simples,
        "CNN Média": cnn_media,
        "CNN Complexa": cnn_complexa
    }

    for nome, criar_modelo in modelos.items():
        print(f"\nTreinando {nome}...")
        modelo = criar_modelo(input_shape=(8, 8, 1), num_classes=10)
        modelo.fit(X_train, y_train, epochs=10, batch_size=32, verbose=0)

        print("Avaliando...")
        y_pred_prob = modelo.predict(X_test)
        y_pred = np.argmax(y_pred_prob, axis=1)

        print(f"Resultados para {nome}:")
        avaliar_modelo(y_test, y_pred)


if __name__ == "__main__":
    main()
