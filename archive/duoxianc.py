import numpy
import multiprocessing

# Same as before
dfs = ['units' + str(i).zfill(5) for i in range(250)]
units = dfs.copy()
k = [str(i).zfill(5) for i in range(500, 218000)]
units.extend(k)
numpy.random.shuffle(units)


# Almost the same as before
def working_fun(inp):
    df, unit = inp
    if unit in df:
        return int(unit[5:])


# This is needed for multiprocessing/threading
if __name__ == "__main__":

    # Create a pool of workers (10 in this case)
    with multiprocessing.Pool(10) as pool:

        # Map some (global) iterable on the pool of workers
        result = pool.map(working_fun, zip(dfs, units))

        # Show the results (note that the function returns None if the unit is not in df)
        print([r for r in result if r is not None])