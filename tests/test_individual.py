import pytest
from ifs.affine_function import AffineFunction
from ifs.ifs_system import IFS
from evolution.individual import IFSIndividual

@pytest.fixture
def sample_ifsindividual():
    affine_functions = [AffineFunction.random_initialization() for _ in range(5)]
    ifs = IFS(functions=affine_functions)
    individual = IFSIndividual(ifs)
    return individual


def test_initialization(sample_ifsindividual):
    individual = sample_ifsindividual

    assert isinstance(individual, IFSIndividual)
    assert any(isinstance(x,AffineFunction) for x in individual.ifs.functions)
    assert individual.fitness == 0.0
    assert individual.degree == 5


def test_copy(sample_ifsindividual):
    individual = sample_ifsindividual
    individual_copy = individual.copy()

    assert individual_copy is not individual
    assert individual_copy.ifs.functions is not individual.ifs.functions
    assert individual_copy.fitness == individual.fitness
    assert len(individual_copy.ifs.functions) == len(individual.ifs.functions)
    assert individual.degree == individual_copy.degree


def test_arithmetic_crossover(sample_ifsindividual):
    # Create another individual for crossover
    another_individual = sample_ifsindividual.copy()
    crossover_result = IFSIndividual.arithmetic_crossover(sample_ifsindividual, another_individual, 0.5)

    assert len(crossover_result) == 2  # Should return two offspring
    assert isinstance(crossover_result[0], IFSIndividual)
    assert isinstance(crossover_result[1], IFSIndividual)
    assert crossover_result[0].degree==crossover_result[1].degree==sample_ifsindividual.degree


def test_vector_crossover(sample_ifsindividual):
    # Create another individual for crossover
    another_individual = sample_ifsindividual.copy()
    crossover_result = IFSIndividual.vector_crossover(sample_ifsindividual, another_individual)

    assert len(crossover_result) == 2
    assert isinstance(crossover_result[0], IFSIndividual)
    assert isinstance(crossover_result[1], IFSIndividual)
    assert crossover_result[0].degree==crossover_result[1].degree==sample_ifsindividual.degree


def test_interspecies_crossover(sample_ifsindividual):
    # Create another individual for crossover
    another_individual = sample_ifsindividual.copy()
    crossover_result = IFSIndividual.interspecies_crossover(sample_ifsindividual, another_individual)

    assert len(crossover_result) == 2
    assert isinstance(crossover_result[0], IFSIndividual)
    assert isinstance(crossover_result[1], IFSIndividual)
    assert crossover_result[0].degree==crossover_result[1].degree==sample_ifsindividual.degree


def test_reassortment(sample_ifsindividual):
    another_individual = IFSIndividual(IFS.random_functions(4,-1,1))
    reassortment_result = IFSIndividual.reassortment(sample_ifsindividual, another_individual)

    assert len(reassortment_result) == 2
    assert isinstance(reassortment_result[0], IFSIndividual)
    assert isinstance(reassortment_result[1], IFSIndividual)


def test_random_mutation(sample_ifsindividual):
    mutated_individual = IFSIndividual.random_mutation(sample_ifsindividual, 1, 0.7, -1, 1)
    print("\nThis is random mutation test:\nMutated individual:")
    x=mutated_individual.ifs.functions[0]
    L=[x.a,x.b,x.c,x.d,x.e,x.f]
    L=[*map(lambda x:round(x,3),L)]
    print(L)
    print("Test individual:")
    y=sample_ifsindividual.ifs.functions[0]
    M=[y.a,y.b,y.c,y.d,y.e,y.f]
    M=[*map(lambda x:round(x,3),M)]
    print(M)

    assert mutated_individual != sample_ifsindividual
    assert len(mutated_individual.ifs.functions) == len(sample_ifsindividual.ifs.functions)
    assert  mutated_individual.degree == sample_ifsindividual.degree


def test_gaussian_mutation(sample_ifsindividual):
    mutated_individual = IFSIndividual.gaussian_mutation(sample_ifsindividual,0.7,0.3,-1,1)
    print("\nThis is gaussian mutation test:\nMutated individual:")
    x = mutated_individual.ifs.functions[0]
    L = [x.a, x.b, x.c, x.d, x.e, x.f]
    L = [*map(lambda x: round(x, 3), L)]
    print(L)
    print("Test individual:")
    y = sample_ifsindividual.ifs.functions[0]
    M = [y.a, y.b, y.c, y.d, y.e, y.f]
    M = [*map(lambda x: round(x, 3), M)]
    print(M)

    assert mutated_individual != sample_ifsindividual
    assert len(mutated_individual.ifs.functions) == len(sample_ifsindividual.ifs.functions)
    assert mutated_individual.degree == sample_ifsindividual.degree
