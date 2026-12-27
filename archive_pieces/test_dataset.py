from skimage import data
import matplotlib.pyplot as plt

# Charger la dataset Coins
image = data.coins()

# Afficher l'image
plt.imshow(image, cmap="gray")
plt.title("Coins Dataset")
plt.axis("off")
plt.show()

# Sauvegarder l'image
plt.imsave("dataset/coins.png", image, cmap="gray")