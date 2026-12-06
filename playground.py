from model import NanoTabPFNModel
from model import NanoTabPFNClassifier
from train import PriorDumpDataLoader
from train import train, get_default_device


model = NanoTabPFNModel(
    embedding_size=96,
    num_attention_heads=4,
    mlp_hidden_size=192,
    num_layers=3,
    num_outputs=2
)

prior = PriorDumpDataLoader(
    "300k_150x5_2.h5",
    num_steps=20, # 2500,
    batch_size=32,
)


device = get_default_device()
model, _ = train(
    model,
    prior,
    lr = 4e-3,
    device = device
)

clf = NanoTabPFNClassifier(model, device)


from sklearn.datasets import load_breast_cancer
from sklearn.metrics import roc_auc_score, accuracy_score
from sklearn.model_selection import train_test_split

X, y = load_breast_cancer(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.5)

clf.fit(X_train, y_train)
prob = clf.predict_proba(X_test)
pred = clf.predict(X_test)
print('ROC AUC', roc_auc_score(y_test, prob[:, 1]))
print('Accuracy', accuracy_score(y_test, pred))
