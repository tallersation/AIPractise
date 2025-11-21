import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans

# 1. Configuration and Data Generation
# Set the random seed for reproducibility
np.random.seed(42)

# Generate synthetic 2D data using random.randint
n_samples = 300
max_value = 100 # Data points will be in the range [0, 100]

# Generate random integer features (simulating uniformly scattered data)
feature1 = np.random.randint(0, max_value, n_samples)
feature2 = np.random.randint(0, max_value, n_samples)

# Combine features into the input matrix X
X = np.column_stack((feature1, feature2))

print(f"Generated {len(X)} uniformly random integer data points between 0 and {max_value}.")
# Note: Since the data is uniformly random, there is no meaningful 'Ground Truth' (y_true).

# 2. Applying the K-Means Algorithm
# Define the number of clusters (K) we want to find for the demonstration plot. 
# We'll choose K=3 for this example.
K_demo = 5
print(f"Applying K-Means with demonstration K = {K_demo} clusters...")

# Initialize and fit the KMeans model
kmeans = KMeans(n_clusters=K_demo, init='k-means++', n_init='auto', max_iter=300, random_state=42)
kmeans.fit(X)

# Get the cluster labels and centroids
y_kmeans = kmeans.predict(X)
centroids = kmeans.cluster_centers_

# 3. Running the Elbow Method to find optimal K
inertia = []
K_range = range(1, 11)

print(f"Calculating inertia for K from {K_range.start} to {K_range.stop - 1} using the Elbow method...")
for k in K_range:
    # We run KMeans multiple times for different values of k
    km = KMeans(n_clusters=k, init='k-means++', n_init='auto', random_state=42)
    km.fit(X)
    # The 'inertia_' attribute is the WCSS (Within-Cluster Sum of Squares)
    inertia.append(km.inertia_)

# 4. Visualization of the Results (3 Subplots)
# Create a figure with three subplots side-by-side: Raw Data, Clustering result, and Elbow plot
fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(21, 6)) # Increased figsize for three plots
plt.style.use('seaborn-v0_8-whitegrid')

# --- Subplot 1: Raw Data (Without Color/Clustering) ---
ax1.scatter(X[:, 0], X[:, 1], s=50, color='gray', alpha=0.7)
ax1.set_title('A: Raw Input Data (Unclustered)')
ax1.set_xlabel('Feature 1 (Random Int)')
ax1.set_ylabel('Feature 2 (Random Int)')
ax1.set_xlim(0, max_value)
ax1.set_ylim(0, max_value)

# --- Subplot 2: Clustered Data (K-Means Result) ---
# Scatter plot the data, coloring points based on the K-Means predicted cluster
ax2.scatter(X[:, 0], X[:, 1], c=y_kmeans, s=50, cmap='viridis', label='Cluster Points')

# Scatter plot the centroids
ax2.scatter(
    centroids[:, 0], 
    centroids[:, 1], 
    c='red', 
    s=200, 
    marker='X', 
    edgecolor='black',
    label='Centroids'
)

ax2.set_title(f'B: K-Means Clustering Result (K={K_demo})')
ax2.set_xlabel('Feature 1 (Random Int)')
ax2.set_ylabel('Feature 2 (Random Int)')
ax2.legend()
ax2.set_xlim(0, max_value)
ax2.set_ylim(0, max_value)


# --- Subplot 3: Elbow Method ---
# Plot inertia against the number of clusters (K)
ax3.plot(K_range, inertia, marker='o', linestyle='-', color='purple')
ax3.set_title('C: Elbow Method for Optimal K')
ax3.set_xlabel('Number of Clusters (K)')
ax3.set_ylabel('WCSS / Inertia')
ax3.grid(True, alpha=0.5)

# Adjust layout and show the plots
plt.tight_layout()
plt.show()

# 5. Final Inertia
print(f"\nWCSS/Inertia for K={K_demo}: {kmeans.inertia_:.2f}")