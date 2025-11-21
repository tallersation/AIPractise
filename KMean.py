from __future__ import annotations

import math
import sys
from io import BytesIO
from typing import List

import imageio
import matplotlib.pyplot as plt
import numpy as np

N_POINTS = 500  # The number of points to cluster
N_CLUSTERS = 5  # The number of clusters
COLORS = ["#3498db", "#2ecc71", "#f1c40f", "#9b59b6", "#e74c3c"]  # The colors of each cluster
EPSILON = sys.float_info.epsilon  # A value that considers machine inaccuracy when calculating zero. Depends on the precision of the data type.


class Point:

    def __init__(self, x: float, y: float, color="grey", magnitude=20):
        """ Point constructor """
        self.x = x  # The x coordinate
        self.y = y  # The y coordinate
        self.color = color  # The points colors
        self.magnitude = magnitude  # The magnitude of the point (size in pyplot)

    def distance_to_point(self, point: Point):
        """ Calculates the points distance from another point """
        delta_x = self.x - point.x  # The difference in x direction
        delta_y = self.y - point.y  # The difference in y direction
        return math.sqrt(delta_x ** 2 + delta_y ** 2)  # The Euclidean distance to the other point


class PointList:

    def __init__(self, points: List[Point] = None, marker: str = "x"):
        """ PointList Constructor """
        if points:
            self.points = points  # points may be a list of Points
        else:
            self.points = []  # or None by default
        self.marker = marker  # The marker (symbol in the pyplot)

    @property
    def x_values(self):
        """ A list of the x values of all points in the list """
        return [point.x for point in self.points]

    @property
    def y_values(self):
        """ A list of the y values of all points in the list """
        return [point.y for point in self.points]

    @property
    def colors(self):
        """ A list of the colors of all points in the list """
        return [point.color for point in self.points]

    @property
    def magnitudes(self):
        """ A list of the magnitudes of all points in the list """
        return [point.magnitude for point in self.points]

    def plot(self):
        """ Returns a scatter plot of itself """
        return plt.scatter(
            x=self.x_values,
            y=self.y_values,
            color=self.colors,
            marker=self.marker,
            s=self.magnitudes
        )

    def append(self, point):
        """ Adds a point to the PointList """
        self.points.append(point)

    def len(self):
        """ Returns the length of the PointsList """
        return len(self.points)

    @property
    def x_sum(self):
        """ The sum of the x values of all points in the list """
        return sum(self.x_values)

    @property
    def y_sum(self):
        """ The sum of the y values of all points in the list """
        return sum(self.y_values)

    @property
    def x_avg(self):
        """ The average of the x values of all points in the list """
        return self.x_sum / self.len()

    @property
    def y_avg(self):
        """ The average of the y values of all points in the list """
        return self.y_sum / self.len()

    def difference(self, other_points_list: PointList) -> float:
        """ Returns the distance between points of two lists """
        differences = []
        for own_point, list_point in zip(self.points, other_points_list.points):
            differences.append(
                (own_point.x - list_point.x) ** 2 + (own_point.y - list_point.y) ** 2
            )
        return math.sqrt(sum(differences))


def random_point(**kwargs):
    """ Create a random point with coordinates x=[0, 1] y=[0, 1]. Bypasses arguments """
    x = np.random.rand(1)
    y = np.random.rand(1)
    return Point(x, y, **kwargs)


def random_points(n: int):
    """ Create a list of n random points """
    points = PointList()
    for _ in range(n):
        points.append(random_point())
    return points


def create_random_cluster_centres(k: int):
    """ Returns k random centres """
    centres = PointList(marker="o")
    for color, _ in zip(COLORS, range(k)):
        centres.append(random_point(color=color, magnitude=150))
    return centres


def create_k_point_lists(k: int):
    """ Returns k instances of PointLists"""
    point_lists = []
    for _ in range(k):
        point_lists.append(PointList())
    return point_lists


def cluster_points(points: PointList, centres: PointList) -> List[PointList]:
    """ Clusters points """
    points = points.points  # deconstruct
    centres = centres.points  # deconstruct
    k = len(centres)  # Number of centres
    clusters = create_k_point_lists(k)  # Create k clusters

    for point in points:  # Iterate over each point
        distances = [point.distance_to_point(centre) for centre in centres]  # calculate the distance for each point to each centre
        min_distance = min(distances)  # Get the shortest distance
        centre_index = distances.index(min_distance)  # Get the centre with this distance
        centre = centres[centre_index]  # The (new) centre of this point is the centre with the shortest distance
        clusters[centre_index].append(point)  # Add the point to the list of the cluster with the centre
        point.color = centre.color  # colorize the point in the color of the centre (visualization only)

    return clusters  # New clusters


def calculate_new_centres(clusters: List[PointList]):
    """ Calculates the new centres of k clusters """
    new_centres = PointList(marker="o")  # Create a new point list for the centres
    for cluster in clusters:  # Iterate over each cluster
        new_centres.append(
            Point(
                x=cluster.x_avg,  # New x coordinate equals the average x value of all points in the cluster
                y=cluster.y_avg,  # New y coordinate equals the average y value of all points in the cluster
                color=cluster.colors[0],  # The color of the first point
                magnitude=150  # Centres are display a bit larger to identify them visually
            )
        )
    return new_centres


def plot_styling():
    plt.figure(facecolor="#111827")  # Background color
    axis = plt.gca()  # Create axis object
    axis.set_facecolor("#111827")  # axis background color
    axis.spines['bottom'].set_color('white')  # axis bottom color
    axis.spines['top'].set_color('white')  # axis top color
    axis.spines['right'].set_color('white')  # axis right color
    axis.spines['left'].set_color('white')  # axis left color
    axis.tick_params(axis='x', colors='white')  # x axis ticks color
    axis.tick_params(axis='y', colors='white')  # y axis ticks color


def k_means(points: PointList, centres: PointList):
    """ The actual algorithm. With lots of stuff only for visualization """

    difference = 1  # initial difference
    n = 1  # initial iteration counter

    while abs(difference) >= abs(0 + EPSILON):  # The shift of the centres in relation to the last iteration is greater than zero
        new_clusters = cluster_points(points, centres)  # Calculate new clusters based on the points and their centres
        new_centres = calculate_new_centres(new_clusters)  # Calculate the new positions of the centres of each cluster based on their points
        difference = new_centres.difference(centres)  # The distance between the centres of this iteration and the previous one

        # Animation only
        plot_styling()  # Apply some styles
        points.plot()  # Plot the points
        centres.plot()  # Plot the centres
        plt.title(f'Iteration {n}', color="white")  # Create a title based on the iteration
        frame_bytes = BytesIO()  # Create an in-memory bytes object
        plt.savefig(frame_bytes)  # Save the plot to the in-memory bytes
        frames.append(frame_bytes)  # Append the plot to the frames
        plt.close("all")  # Close all plots to free the memory
        # / Animation only

        centres = new_centres  # Set the new centres as the centres for the next iteration
        n += 1  # Increment the iteration count

    with imageio.get_writer('k-means.gif', mode='I', duration=0.5) as writer:  # Create an animate gif from the frames
        for frame in frames:  # Iterate over each frame
            image = imageio.imread(frame)  # Read the bytes
            writer.append_data(image)  # Append it to the animation


if __name__ == '__main__':
    points = random_points(N_POINTS)
    centres = create_random_cluster_centres(k=N_CLUSTERS)
    frames = list()

    # Initial View
    plot_styling()
    points.plot()
    centres.plot()
    plt.title("Initialization", color="white")
    frame_bytes = BytesIO()
    plt.savefig(frame_bytes)
    frames.append(frame_bytes)

    # Run the Algorithm
    k_means(points, centres)