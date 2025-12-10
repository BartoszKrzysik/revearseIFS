import random

from ifs.affine_function import AffineFunction
from ifs.ifs_system import IFS

class IFSIndividual:
    def __init__(self, ifs: IFS):
        """
        Initializes the IFS individual with IFS object:

        ifs: IFS - iterated functions system
        degree: int - degree of IFS, which is number of affine functions in the system
        fitness: float - current fitness, initilized as 0.0
        """
        if not isinstance(ifs, IFS):
            raise TypeError("*args must be IFS")

        self.ifs = ifs
        self.degree=len(ifs.functions)
        self.fitness = 0.0


    def copy(self):
        """
        Creates deep copy of an IFSIndividual
        :return: IFSIndividual
        """
        new_obj_ifs=IFS(functions=[f.copy for f in self.ifs.functions])
        new_obj = IFSIndividual(new_obj_ifs)
        new_obj.fitness = self.fitness
        return new_obj


    @staticmethod
    def arithmetic_crossover(parent1 : 'IFSIndividual', parent2: 'IFSIndividual', a:float):
        """
        Performs arithmetic crossover on parents, producing two offsprings, according to a formula:
        p1,p2-parents; c1,c2-children; a- float in range [0,1]
        c1= p1 * (1 - a) + p2 * a;
        c2= p1 * a + p2 * (1 - a);

        Operator is applied to each affine function in the system. Degree of IFSes must be equal.

        :param parent1: IFSIndividual of degree n
        :param parent2: IFSIndividual of degree n
        :param a: float in range [0,1]
        :return: a tuple of IFSIndividuals (child1, child2)
        """
        if any(not isinstance(x, IFSIndividual) for x in [parent1,parent2]):
            raise TypeError("parents must be of type IFSIndividual")
        if not isinstance(a, float):
            raise TypeError("a must be float")
        if a < 0 or a > 1:
            raise ValueError("a must be in range [0,1]")
        if parent1.degree != parent2.degree:
            raise ValueError("IFSes must have equal degree")

        a_=1-a

        for f in range(parent1.degree):
            p1 = parent1.ifs.functions[f]
            p2 = parent2.ifs.functions[f]
            f1 = AffineFunction(p1.a*a_ + p2.a*a, p1.b*a_ + p2.b*a, p1.c*a_ + p2.c*a, p1.d*a_+p2.d*a, p1.e*a_+p2.e*a, p1.f*a_+p2.f*a)
            f2 = AffineFunction(p1.a*a + p2.a*a_, p1.b*a + p2.b*a_, p1.c*a + p2.c*a_, p1.d*a + p2.d*a_, p1.e*a + p2.e*a_, p1.f*a + p2.f*a_)
            if f==0:
                c1_ifs = IFS([f1])
                c2_ifs = IFS([f2])
            else:
                c1_ifs.append(f1,1)
                c2_ifs.append(f2,1)

        c1_ifs.validate_probabilities()
        c2_ifs.validate_probabilities()

        c1 = IFSIndividual(c1_ifs)
        c2 = IFSIndividual(c2_ifs)

        return (c1,c2)



    @staticmethod
    def vector_crossover(parent1: 'IFSIndividual', parent2: 'IFSIndividual'):
        """
        Performs one-point vector crossover on parents of the same species, producing two offsprings.

        Operator is applied to each affine function in the system. Degree of IFSes must be equal.

        :param parent1: IFSIndividual of degree n
        :param parent2: IFSIndividual of degree n
        :return: a tuple of IFSIndividuals (child1, child2)
        """
        if any(not isinstance(x, IFSIndividual) for x in [parent1, parent2]):
            raise TypeError("parents must be of type IFSIndividual")
        if parent1.degree != parent2.degree:
            raise ValueError("IFSes must have equal degree")

        for f in range(parent1.degree):
            p1 = parent1.ifs.functions[f]
            p2 = parent2.ifs.functions[f]

            v1=[p1.a, p1.b, p1.c, p1.d, p1.e, p1.f]
            v2=[p2.a, p2.b, p2.c, p2.d, p2.e, p2.f]

            point = random.randint(1, 5)

            child1 = v1[:point] + v2[point:]
            child2 = v2[:point] + v1[point:]

            f1 = AffineFunction(*child1)
            f2 = AffineFunction(*child2)
            if f==0:
                c1_ifs = IFS([f1])
                c2_ifs = IFS([f2])
            else:
                c1_ifs.append(f1,1)
                c2_ifs.append(f2,1)

        c1_ifs.validate_probabilities()
        c2_ifs.validate_probabilities()

        c1 = IFSIndividual(c1_ifs)
        c2 = IFSIndividual(c2_ifs)

        return (c1, c2)



    @staticmethod
    def interspecies_crossover(parent1: 'IFSIndividual', parent2: 'IFSIndividual'):
        """
        Performs one-point vector crossover on parents from different species, producing two offsprings.

        Operator is applied to each affine function in the system. Degree of IFSes do not have to be equal.
        Offspring created this way is of the same species as the parents.

        :param parent1: IFSIndividual of degree n
        :param parent2: IFSIndividual of degree m
        :return: a tuple of IFSIndividuals (child1, child2)
        """
        if any(not isinstance(x, IFSIndividual) for x in [parent1, parent2]):
            raise TypeError("parents must be of type IFSIndividual")

        for f in range( max(parent1.degree,parent2.degree) ):
            if f <= min(parent1.degree,parent2.degree):
                p1 = parent1.ifs.functions[f]
                p2 = parent2.ifs.functions[f]
            else:
                if parent1.degree > parent2.degree:
                    p1 = parent1.ifs.functions[f]
                    p2 = parent2.ifs.functions[random.randint(0,parent2.degree-1)] #tutaj losujemy
                else:
                    p1 = parent1.ifs.functions[random.randint(0,parent1.degree-1)] #tutaj losujemy
                    p2 = parent2.ifs.functions[f]

            v1 = [p1.a, p1.b, p1.c, p1.d, p1.e, p1.f]
            v2 = [p2.a, p2.b, p2.c, p2.d, p2.e, p2.f]

            point = random.randint(1, 5)

            child1 = v1[:point] + v2[point:]
            child2 = v2[:point] + v1[point:]

            f1 = AffineFunction(*child1)
            f2 = AffineFunction(*child2)
            if f==0:
                c1_ifs = IFS([f1])
                c2_ifs = IFS([f2])
            else:
                c1_ifs.append(f1,1)
                c2_ifs.append(f2,1)

        c1_ifs.validate_probabilities()
        c2_ifs.validate_probabilities()

        c1 = IFSIndividual(c1_ifs)
        c2 = IFSIndividual(c2_ifs)

        return (c1, c2)



    @staticmethod
    def reassortment(parent1: 'IFSIndividual', parent2: 'IFSIndividual'):
        """
        Operator of reassortment, which randomly chooses one function from each parent and exchanges them to produce
        new offspring.

        The degrees can be different. Offspring produced is of the same degree as parents.
        :param parent1: IFSIndividual of degree n
        :param parent2: IFSIndividual of degree m
        :return: a tuple of IFSIndividuals (child1, child2)
        """

        if any(not isinstance(x, IFSIndividual) for x in [parent1, parent2]):
            raise TypeError("parents must be of type IFSIndividual")

        c1 = parent1.copy()
        func_1=random.randint(0,parent1.degree-1) # nr of function to be exchanged from first IFS
        p1 = parent1.ifs.functions[func_1].copy

        c2 = parent2.copy()
        func_2=random.randint(0, parent2.degree - 1) # nr of function to be exchanged from second IFS
        p2 = parent2.ifs.functions[func_2].copy

        c1.ifs.functions[func_1]=p2
        c2.ifs.functions[func_2]=p1

        return (c1, c2)



    @staticmethod
    def random_mutation(
            individual : 'IFSIndividual', mutation_rate : float, mutation_scale : float, low: float, high: float):
        """
        Performs random mutation on an IFSIndividual, using uniform distribution. Mutation rate and scale are given.
        Values are clipped to stay within [low, high].

        :param individual: IFSIndividual of degree n
        :param mutation_rate: float, in range [0,1], probability of mutation per coefficient
        :param mutation_scale: float, in range [0,1], to allow only small changes
        :param low: float, lower bound of coefficient range
        :param high: float, upper bound of coefficient range
        :return: mutated IFSIndividual
        """

        if not isinstance(individual, IFSIndividual):
            raise TypeError("individual must be of type IFSIndividual")
        if any(not isinstance(x, (float,int)) for x in[mutation_scale,mutation_rate,high,low]):
            raise TypeError("mutation parameters and mutation bounds must be float or int")
        if any(x < 0 or x > 1 for x in [mutation_rate,mutation_scale]):
            raise ValueError("mutation parameters must be in range [0,1]")
        if high <= low:
            raise ValueError("upper bound must be greater than the lower bound")

        mutated_individual = individual.copy()

        for func in mutated_individual.ifs.functions:
            params = [func.a, func.b, func.c, func.d, func.e, func.f]
            for j in range(6):
                if random.uniform(0, 1) < mutation_rate:
                    noise = random.uniform(-mutation_scale, mutation_scale)
                    params[j] = max(min(params[j]+noise,high),low) # clip to be in range [low,high]
            func.a, func.b, func.c, func.d, func.e, func.f = params

        return mutated_individual



    @staticmethod
    def gaussian_mutation(
            individual: 'IFSIndividual', mutation_rate: float, mutation_scale: float, low: float, high: float):
        """
        Performs Gaussian mutation on an IFSIndividual.
        Each coefficient is mutated by adding noise from a normal distribution N(0, d),
        where d = mutation_scale * (high - low).
        Mutation rate and scale are given. Values are clipped to stay within [low, high].

        :param individual: IFSIndividual of degree n
        :param mutation_rate: float, in range [0,1], probability of mutation per coefficient
        :param mutation_scale: float, in range [0,1], controls the standard deviation of mutation
        :param low: float, lower bound of coefficient range
        :param high: float, upper bound of coefficient range
        :return: mutated IFSIndividual
        """

        if not isinstance(individual, IFSIndividual):
            raise TypeError("individual must be of type IFSIndividual")
        if any(not isinstance(x, (float, int)) for x in [mutation_scale, mutation_rate, high, low]):
            raise TypeError("mutation parameters and mutation bounds must be float or int")
        if any(x < 0 or x > 1 for x in [mutation_rate, mutation_scale]):
            raise ValueError("mutation parameters must be in range [0,1]")
        if high <= low:
            raise ValueError("upper bound must be greater than lower bound")

        d = mutation_scale * (high - low)

        mutated_individual = individual.copy()

        for func in mutated_individual.ifs.functions:
            params = [func.a, func.b, func.c, func.d, func.e, func.f]
            for j in range(6):
                if random.uniform(0, 1) < mutation_rate:
                    noise = random.gauss(0, d)
                    params[j] = max(min(params[j] + noise, high), low)
            func.a, func.b, func.c, func.d, func.e, func.f = params

        return mutated_individual