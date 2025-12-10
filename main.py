import numpy as np
import matplotlib.pyplot as plt

from evaluation.image_rasterizer import ImageRasterizer
from evaluation.fitness_evaluator import FitnessEvaluator
from evolution.evolutionary_algorithm import EvolutionaryAlgorithm
from ifs.affine_function import AffineFunction
from ifs.ifs_system import IFS

#W pierwszej kolejności - wykorzystujemy dywan sierpińskiego.
#Dywan Sierpińskiego to jeden z najprostszych fraktali, który można zdefiniować rekurencyjnie.

def main():
    #3 znane odwzorowania (f1, f2, f3)
    f1 = AffineFunction(
        a=0.5, b=0.0,  # x' = 0.5*x + 0*y
        c=0.0, d=0.5,  # y' = 0*x + 0.5*y
        e=0.0, f=0.0   # + (0,0)
    )
    f2 = AffineFunction(
        a=0.5, b=0.0,
        c=0.0, d=0.5,
        e=0.5, f=0.0 
    )
    f3 = AffineFunction(
        a=0.5, b=0.0,
        c=0.0, d=0.5,
        e=0.25, f=np.sqrt(3)/4 
    )
    sierpinski_ifs = IFS([f1, f2, f3])

    points = sierpinski_ifs.draw_points(num_points=5000, discard=20)

#---------------------------------------------------------------
    #Wizualizacja
    plt.figure(figsize=(6, 6))
    plt.scatter(points[:, 0], points[:, 1], s=1)
    plt.title("Trójkąt Sierpińskiego – 3 odwzorowania")
    plt.axis("equal")
    plt.show()

if __name__ == "__main__":
    main()

#Każde odwzorowanie zwęża (skala 1/2) oryginalny kształt i przesuwa go tak, by „układały się” w większy trójkąt.
#W efekcie po kilku iteracjach otrzymujemy fraktal, który wygląda jak trójkąt Sierpińskiego.
#W tym przykładzie nie ma żadnej pętli ewolucyjnej – bo z góry znamy przekształcenia!
#korzystam z chaos game dla bardzo prostego przypadku trójkąta Sierpińskiego.
#Problem odwrotnego IFS to znalezienie przekształceń afinicznych, które generują dany fraktal.
#Pochylimy się nad danym problemem w kolejnych krokach.
#W wersji bardzo uproszczonej - dla znanej liczby odwzorowań zwężających (IFS Inverse)
#Jak jest fitness function - dla danego obrazka odpowiednie wagi (np. 1/2). Dobrze to działa, gdy wagi zmieniają się w trakcie
#działania programu (Bo mając obraz bazowy i wygenerowany, część pikseli się pokrywa, a część pikseli jest, a ich nie powinno być,
#a części nie ma a powinny być.)