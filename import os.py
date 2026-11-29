import os

string1 = os.path.abspath(__file__)
string2 = os.path.dirname(os.path.abspath(__file__))
string3 = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data.csv")

print(string1)
print(string2)
print(string3)
