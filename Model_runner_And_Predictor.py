# this file is used for predicting the flower species with the custom new inputs

# Here we direct import the model's pickle file to predict against new value.

import pickle

with open("iris_model.pkl", "rb") as file:
    loaded_model = pickle.load(file)

sample = [
    [5.1, 3.5, 1.4, 0.2],
    [4.8,3.0,1.5,0.3],  
    [5.6, 4.8, 3.2, 4.0]    
]

flowers = ['Setosa', 'Versicolor', 'Virginica']

prediction = loaded_model.predict(sample)

print("\nPrdicting Species from custom Input:",)
for si,pidx in enumerate(prediction):
    print(f"""
Input      : {sample[si]}
Preciction : {pidx} : {flowers[pidx]}
""")

