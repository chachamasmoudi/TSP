import random
import math
import time
from typing import List, Tuple, Set
import matplotlib.pyplot as plt


class TabuSearchTSP:
    """
    Implémentation de la Recherche Tabou pour le Problème du Voyageur de Commerce
    """

    def __init__(self, cities: List[Tuple[float, float]], tabu_size: int = 10, max_iter: int = 1000):
        """
        Initialise l'algorithme de Recherche Tabou

        Args:
            cities: Liste des coordonnées des villes (x, y)
            tabu_size: Taille de la liste tabou
            max_iter: Nombre maximum d'itérations
        """
        self.cities = cities
        self.n = len(cities)
        self.tabu_size = tabu_size
        self.max_iter = max_iter
        self.tabu_list = []

    def distance(self, city1: Tuple[float, float], city2: Tuple[float, float]) -> float:
        """Calcule la distance euclidienne entre deux villes"""
        return math.sqrt((city1[0] - city2[0]) ** 2 + (city1[1] - city2[1]) ** 2)

    def total_distance(self, solution: List[int]) -> float:
        """Calcule la distance totale d'un chemin"""
        total = 0
        for i in range(self.n):
            total += self.distance(
                self.cities[solution[i]],
                self.cities[solution[(i + 1) % self.n]]
            )
        return total

    def generate_initial_solution(self) -> List[int]:
        """Génère une solution initiale aléatoire"""
        solution = list(range(self.n))
        random.shuffle(solution)
        return solution

    def get_neighbors(self, solution: List[int]) -> List[List[int]]:
        """Génère les voisins par échange de deux villes (2-opt)"""
        neighbors = []
        for i in range(self.n):
            for j in range(i + 1, self.n):
                neighbor = solution.copy()
                neighbor[i], neighbor[j] = neighbor[j], neighbor[i]
                neighbors.append(neighbor)
        return neighbors

    def is_tabu(self, move: Tuple[int, int]) -> bool:
        """Vérifie si un mouvement est dans la liste tabou"""
        return move in self.tabu_list

    def update_tabu_list(self, move: Tuple[int, int]):
        """Met à jour la liste tabou"""
        self.tabu_list.append(move)
        if len(self.tabu_list) > self.tabu_size:
            self.tabu_list.pop(0)

    def search(self) -> Tuple[List[int], float, List[float]]:
        """
        Exécute l'algorithme de Recherche Tabou

        Returns:
            Tuple contenant:
            - Meilleure solution trouvée
            - Distance de la meilleure solution
            - Historique des distances
        """
        # Solution initiale
        current_solution = self.generate_initial_solution()
        best_solution = current_solution.copy()
        current_distance = self.total_distance(current_solution)
        best_distance = current_distance

        # Historique pour visualisation
        history = [best_distance]

        # Boucle principale
        for iteration in range(self.max_iter):
            # Génération des voisins
            neighbors = self.get_neighbors(current_solution)
            best_neighbor = None
            best_neighbor_distance = float('inf')
            best_move = None

            # Évaluation des voisins
            for neighbor in neighbors:
                # Trouver le mouvement effectué
                for i in range(self.n):
                    if neighbor[i] != current_solution[i]:
                        for j in range(i + 1, self.n):
                            if neighbor[j] != current_solution[j]:
                                move = (min(neighbor[i], neighbor[j]),
                                        max(neighbor[i], neighbor[j]))
                                break
                        break

                neighbor_distance = self.total_distance(neighbor)

                # Critère d'aspiration (même si tabou, accepte si meilleur que le meilleur global)
                if neighbor_distance < best_distance:
                    best_neighbor = neighbor
                    best_neighbor_distance = neighbor_distance
                    best_move = move
                    break

                # Vérifie si non tabou et meilleur que le meilleur voisin actuel
                if not self.is_tabu(move) and neighbor_distance < best_neighbor_distance:
                    best_neighbor = neighbor
                    best_neighbor_distance = neighbor_distance
                    best_move = move

            # Mise à jour des solutions
            if best_neighbor is not None:
                current_solution = best_neighbor
                current_distance = best_neighbor_distance

                if best_move is not None:
                    self.update_tabu_list(best_move)

                # Mise à jour de la meilleure solution globale
                if current_distance < best_distance:
                    best_solution = current_solution.copy()
                    best_distance = current_distance

            history.append(best_distance)

            # Affichage de la progression
            if iteration % 100 == 0:
                print(f"Iteration {iteration}: Best distance = {best_distance:.2f}")

        return best_solution, best_distance, history

    def plot_solution(self, solution: List[int], title: str = "Solution TSP"):
        """Visualise la solution"""
        x = [self.cities[i][0] for i in solution] + [self.cities[solution[0]][0]]
        y = [self.cities[i][1] for i in solution] + [self.cities[solution[0]][1]]

        plt.figure(figsize=(10, 6))
        plt.plot(x, y, 'o-', linewidth=2, markersize=8)
        plt.scatter(x[0], y[0], c='red', s=200, marker='*', label='Start/End')

        for i, city in enumerate(solution):
            plt.annotate(str(i), (self.cities[city][0], self.cities[city][1]),
                         fontsize=12)

        plt.title(f"{title} (Distance: {self.total_distance(solution):.2f})")
        plt.xlabel("X")
        plt.ylabel("Y")
        plt.grid(True)
        plt.legend()
        plt.show()

    def plot_convergence(self, history: List[float]):
        """Visualise la convergence de l'algorithme"""
        plt.figure(figsize=(10, 6))
        plt.plot(history, linewidth=2)
        plt.title("Convergence de la Recherche Tabou")
        plt.xlabel("Itération")
        plt.ylabel("Distance")
        plt.grid(True)
        plt.show()


# ==================== EXEMPLE D'UTILISATION ====================

def main():
    # Génération aléatoire de villes
    random.seed(42)
    n_cities = 20
    cities = [(random.uniform(0, 100), random.uniform(0, 100)) for _ in range(n_cities)]

    print("=" * 60)
    print("RECHERCHE TABOU POUR LE PROBLÈME DU VOYAGEUR DE COMMERCE")
    print("=" * 60)
    print(f"Nombre de villes: {n_cities}")
    print(f"Taille de la liste tabou: 10")
    print(f"Nombre maximum d'itérations: 1000")
    print("-" * 60)

    # Création et exécution de l'algorithme
    ts = TabuSearchTSP(cities, tabu_size=10, max_iter=1000)

    start_time = time.time()
    best_solution, best_distance, history = ts.search()
    execution_time = time.time() - start_time

    print("-" * 60)
    print(f"RÉSULTATS:")
    print(f"Meilleure distance trouvée: {best_distance:.2f}")
    print(f"Solution: {best_solution}")
    print(f"Temps d'exécution: {execution_time:.2f} secondes")
    print("=" * 60)

    # Visualisation
    ts.plot_solution(best_solution, "Meilleure solution trouvée")
    ts.plot_convergence(history)

    # Pour tester avec une solution initiale spécifique
    print("\n\nTest avec solution initiale différente:")
    initial_solution = list(range(n_cities))
    random.shuffle(initial_solution)
    print(f"Solution initiale: {initial_solution}")
    print(f"Distance initiale: {ts.total_distance(initial_solution):.2f}")


# ==================== VERSION SIMPLIFIÉE ====================

class TabuSearchSimple:
    """
    Version simplifiée de la Recherche Tabou pour problèmes génériques
    """

    def __init__(self, objective_func, neighbor_func, tabu_size=10, max_iter=100):
        """
        Args:
            objective_func: Fonction objectif à minimiser
            neighbor_func: Fonction générant les voisins d'une solution
            tabu_size: Taille de la liste tabou
            max_iter: Nombre maximum d'itérations
        """
        self.objective_func = objective_func
        self.neighbor_func = neighbor_func
        self.tabu_size = tabu_size
        self.max_iter = max_iter
        self.tabu_list = []

    def search(self, initial_solution):
        """Recherche Tabou générique"""
        current = initial_solution
        best = current.copy() if hasattr(current, 'copy') else current
        best_value = self.objective_func(current)

        for _ in range(self.max_iter):
            neighbors = self.neighbor_func(current)
            best_neighbor = None
            best_neighbor_value = float('inf')

            for neighbor in neighbors:
                neighbor_value = self.objective_func(neighbor)

                # Critère d'aspiration
                if neighbor_value < best_value:
                    best_neighbor = neighbor
                    best_neighbor_value = neighbor_value
                    break

                # Évite les solutions taboues (simplifié)
                if str(neighbor) not in self.tabu_list and neighbor_value < best_neighbor_value:
                    best_neighbor = neighbor
                    best_neighbor_value = neighbor_value

            if best_neighbor is not None:
                current = best_neighbor

                # Mise à jour liste tabou (simplifiée)
                self.tabu_list.append(str(current))
                if len(self.tabu_list) > self.tabu_size:
                    self.tabu_list.pop(0)

                # Mise à jour meilleure solution
                if best_neighbor_value < best_value:
                    best = best_neighbor.copy() if hasattr(best_neighbor, 'copy') else best_neighbor
                    best_value = best_neighbor_value

        return best, best_value


if __name__ == "__main__":
    main()