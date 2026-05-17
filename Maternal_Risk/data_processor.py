import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer

class DataProcessor:
    def __init__(self, file_path):
        self.file_path = file_path
        self.scaler = StandardScaler()
        self.imputer = SimpleImputer(missing_values=np.nan, strategy='mean')
        self.mapping = {'dusuk': 0, 'orta': 1, 'yuksek': 2}
        self.reverse_mapping = {0: 'Dusuk Risk', 1: 'Orta Risk', 2: 'Yuksek Risk'}

    def load_and_preprocess(self):
        df = pd.read_csv(self.file_path)

        # risk duzeyini sayisala cevir
        if df['Risk_Duzeyi'].dtype == 'object':
            df['Risk_Duzeyi'] = df['Risk_Duzeyi'].map(self.mapping)

        X = df.drop('Risk_Duzeyi', axis=1)
        y = df['Risk_Duzeyi']

        # eksik veri tamamlama
        cols = X.columns
        X_imputed = self.imputer.fit_transform(X)
        X = pd.DataFrame(X_imputed, columns=cols)

        # train-test split
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

        # scaling
        X_train = self.scaler.fit_transform(X_train)
        X_test = self.scaler.transform(X_test)

        return X_train, X_test, y_train, y_test

    def preprocess_input(self, input_data):
        # tekil veri on isleme
        imputed_data = self.imputer.transform(input_data)
        return self.scaler.transform(imputed_data)