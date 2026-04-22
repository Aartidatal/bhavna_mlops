from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

# Load dataset
iris = load_iris()
X = iris.data
y = iris.target

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# Train model (version 1)
model = DecisionTreeClassifier(max_depth=2)
model.fit(X_train, y_train)

# Predict
y_pred = model.predict(X_test)

# Accuracy
print("Accuracy:", accuracy_score(y_test, y_pred))


# git init
# git remote add origin repo_link
#git add .
#git commit -m "  "
#git tag v1
#git push origin v1
#change value in code
#git add . ,git commit -m " "
#git tag v2
#git push origin v2