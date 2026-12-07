
from sklearn.datasets import load_iris
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt

iris = load_iris()
x = iris.data

model = KMeans(n_clusters=3, random_state=42, n_init=10)
model.fit(x)

plt.scatter(x[:, 0], x[:, 3], c=model.labels_,
            cmap='rainbow', marker='o', s=50)

plt.xlabel("Sepal Length")
plt.ylabel("Petal Width")
plt.title("K-Means Clustering (Praanay T003)")
plt.show()
