

# Import Libraries
import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics.pairwise import cosine_similarity
from mpl_toolkits.mplot3d import Axes3D

data = pd.read_csv("OnlineRetail.csv")
print(os.listdir())

print("Dataset Shape:", data.shape)
print(data.head())

# Remove missing CustomerID
data = data.dropna(subset=['CustomerID'])

# Remove cancelled orders
data = data[data['Quantity'] > 0]

# Create Total Price column
data['TotalPrice'] = data['Quantity'] * data['UnitPrice']

# Convert CustomerID to integer
data['CustomerID'] = data['CustomerID'].astype(int)

print("Cleaned Data Shape:", data.shape)

customer_data = data.groupby('CustomerID').agg({
    'Quantity':'sum',
    'TotalPrice':'sum',
    'InvoiceNo':'nunique'
})

customer_data.columns = ['TotalQuantity','TotalSpent','TotalOrders']

print(customer_data.head())

scaler = StandardScaler()
scaled_data = scaler.fit_transform(customer_data)


kmeans = KMeans(n_clusters=4, random_state=42)
customer_data['Cluster'] = kmeans.fit_predict(scaled_data)

print(customer_data.head())

plt.figure()

plt.scatter(
    customer_data['TotalQuantity'],
    customer_data['TotalSpent'],
    c=customer_data['Cluster']
)

plt.xlabel("Total Quantity Purchased")
plt.ylabel("Total Money Spent")
plt.title("Customer Segmentation")

plt.show()

# Create Customer-Product Matrix
customer_product_matrix = pd.pivot_table(
    data,
    index='CustomerID',
    columns='StockCode',
    values='Quantity',
    fill_value=0
)

# Calculate similarity
similarity = cosine_similarity(customer_product_matrix)

similarity_df = pd.DataFrame(
    similarity,
    index=customer_product_matrix.index,
    columns=customer_product_matrix.index
)

def recommend_products(customer_id, top_n=5):

    if customer_id not in customer_product_matrix.index:
        print("Customer not found")
        return

    similar_customers = similarity_df[customer_id].sort_values(ascending=False)[1:6]

    similar_ids = similar_customers.index

    products = customer_product_matrix.loc[similar_ids]

    recommended = products.sum().sort_values(ascending=False)

    return recommended.head(top_n)
# Example Recommendation
print("Recommended Products for Customer 13047")
customer_id = customer_product_matrix.index[0]

print("Recommended Products for Customer:", customer_id)

print(recommend_products(customer_id))

print(recommend_products(13047))
fig = plt.figure()
ax = fig.add_subplot(111, projection='3d')

ax.scatter(
    customer_data['TotalQuantity'],
    customer_data['TotalSpent'],
    customer_data['TotalOrders'],
    c=customer_data['Cluster']
)

ax.set_xlabel("Quantity")
ax.set_ylabel("Spent")
ax.set_zlabel("Orders")

plt.title("3D Customer Segmentation")

plt.show()