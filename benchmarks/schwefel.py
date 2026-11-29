{
  "nbformat": 4,
  "nbformat_minor": 0,
  "metadata": {
    "colab": {
      "provenance": [],
      "authorship_tag": "ABX9TyNb3dTUkOJkGH6PSYmf/09W"
    },
    "kernelspec": {
      "name": "python3",
      "display_name": "Python 3"
    },
    "language_info": {
      "name": "python"
    }
  },
  "cells": [
    {
      "cell_type": "code",
      "execution_count": 1,
      "metadata": {
        "id": "8uLEkQ_GTBWU"
      },
      "outputs": [],
      "source": [
        "import numpy as np"
      ]
    },
    {
      "cell_type": "code",
      "source": [
        "BOUNDS = (-500, 500)\n",
        "REFERENCE_F = 0.0"
      ],
      "metadata": {
        "id": "uhDqHooLA1HK"
      },
      "execution_count": 2,
      "outputs": []
    },
    {
      "cell_type": "code",
      "source": [
        "def reference_x(d):\n",
        "  #return the reference optimal point\n",
        "  return np.array([420.9687462275036] * d)"
      ],
      "metadata": {
        "id": "TtioAFWnA3Kp"
      },
      "execution_count": 3,
      "outputs": []
    },
    {
      "cell_type": "code",
      "source": [
        "def schwefel(x):\n",
        "  #calculate the objective value\n",
        "  x = np.array(x)\n",
        "  d = len(x)\n",
        "\n",
        "  result = 418.9828872724338 * d - np.sum(x * np.sin(np.sqrt(np.abs(x))))\n",
        "\n",
        "  return result"
      ],
      "metadata": {
        "id": "gouRRj1ATN8Y"
      },
      "execution_count": 4,
      "outputs": []
    },
    {
      "cell_type": "code",
      "source": [
        "print(schwefel([420, 400]))  #Parent testcase\n",
        "print(schwefel([420, 420]))  #Improved child after Mutation & Local Search\n",
        "print(schwefel([420.9687462275036, 420.9687462275036])) #global min"
      ],
      "metadata": {
        "colab": {
          "base_uri": "https://localhost:8080/"
        },
        "id": "8C0t6X9yUd8O",
        "outputId": "be21eda0-4c57-49b6-efed-347cc016eb80"
      },
      "execution_count": 5,
      "outputs": [
        {
          "output_type": "stream",
          "name": "stdout",
          "text": [
            "53.92315664396244\n",
            "0.23673932515941942\n",
            "0.0\n"
          ]
        }
      ]
    }
  ]
}