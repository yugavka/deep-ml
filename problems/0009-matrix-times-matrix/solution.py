def matrixmul(a: list[list[int | float]],
              b: list[list[int | float]]) -> list[list[int | float]] | int:
    if not a or not b or len(a[0]) != len(b):
        return -1

    rows_a = len(a)
    cols_b = len(b[0])
    inner_dim = len(b)

    return [
        [
            sum(a[i][k] * b[k][j] for k in range(inner_dim))
            for j in range(cols_b)
        ]
        for i in range(rows_a)
    ]
