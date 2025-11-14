# Questão 1 

import scipy.io # Para carregar o arquivo .mat
import numpy as np
import matplotlib.pyplot as plt

# Lê o arquivo .mat e armazena todas as variáveis dentro de um dicionário
mat = scipy.io.loadmat('rawdata.mat')
# Pega só a matriz 'rawdata'(que possui os dados) de dentro do dicionário
rawdata = mat['rawdata']

# Fatias 
slices = [6, 10, 14, 18, 22]

# Loop para reconstruir e mostrar cada slice
for s in slices:
    # Seleciona o espaço-k dessa fatia
    espaçok = rawdata[:, :, s]

    # Primeiro ajusta as frequências, depois aplica a transformada inversa
    imagem = np.fft.ifft2(np.fft.ifftshift(espaçok))

    # Calcula as magnitudes
    espaçok_mag = np.abs(espaçok)
    imagem_mag = np.abs(imagem)

    # Mostra lado a lado: espaço-k e imagem
    plt.figure(figsize=(9, 4)) # largura, altura

    plt.subplot(1, 2, 1) # nlinhas, ncolunas, local do gráfico
    plt.imshow(espaçok_mag, cmap='gray')
    plt.title(f'Espaço-k (slice {s})')
    plt.axis('off') # Sem eixos pra deixar mais limpo

    plt.subplot(1, 2, 2)
    plt.imshow(imagem_mag, cmap='gray')
    plt.title(f'Imagem reconstruída (slice {s})')
    plt.axis('off')

    plt.tight_layout() # Ajusta o espaçamento 
    plt.show()