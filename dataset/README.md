Group 14 | Mohamed Waleed (222101448), Mohamed AbuBakr Ali (222101295), Kareem Osama (222101196)

# Reproducing the MovieLens 1M split

1. Download [MovieLens 1M from GroupLens](https://files.grouplens.org/datasets/movielens/ml-1m.zip).
2. Extract the ml-1m directory here. The input path from the project root is `dataset/ml-1m/ratings.dat`.
3. From the project root, run `python utils/data_prep.py`. The script uses seed 425.
4. Verify 800,194 full training rows and 200,015 test rows. The inner split has 640,199 fitting rows and 159,995 validation rows. The target list contains 30 users.

The input ratings.dat has SHA-256 `133831a9e67a010fecb01c466827f2d50bff11d3673edaf49c9710d0b95c1dfc`.
The processed folder includes the split summary and target list. The full rating matrices are reconstructed locally.
See the [source and usage terms](https://files.grouplens.org/datasets/movielens/ml-1m-README.txt).
