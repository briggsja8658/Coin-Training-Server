import numpy as Numpy
a = Numpy.array([[1,2],[3,4]])
b=Numpy.array([5,11])
print(f"Value of Array\n{a}")

aInverted = Numpy.linalg.inv(a) #invert a so it can be used to find the value of 
print(f"Value of Array Inverted\n{aInverted}")

x = Numpy.dot(aInverted, b)
print(f"Value of x\n{x}")

checkValue = Numpy.dot(a,x)
print(f"Value check\n{checkValue}")
print(f"Does \n{b} == {checkValue}")

