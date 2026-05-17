from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

class ModelEngine:
    def __init__(self):
        # kullanilacak modeller
        self.models = {
            "Logistic Regression": LogisticRegression(random_state=42),
            "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
            "SVM": SVC(probability=True, random_state=42),
            "KNN": KNeighborsClassifier(n_neighbors=5),
            "Decision Tree": DecisionTreeClassifier(random_state=42)
        }
        self.trained_models = {}
        self.accuracies = {}

    def train_and_evaluate(self, X_train, X_test, y_train, y_test):
        results = {}
        for name, model in self.models.items():
            model.fit(X_train, y_train)
            self.trained_models[name] = model
            
            y_pred = model.predict(X_test)
            acc = accuracy_score(y_test, y_pred)
            self.accuracies[name] = acc
            results[name] = acc
            
        return results

    def predict_risk(self, model_name, processed_input):
        # secilen modelden sonuc al
        model = self.trained_models[model_name]
        prediction = model.predict(processed_input)
        return prediction[0]