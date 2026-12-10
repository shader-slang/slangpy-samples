// SPDX-License-Identifier: Apache-2.0

implementing NeuralNetworks;

__include basetypes.IModel;
__include basetypes.DiffCoopVec;

import slangpy;

/*
    Represents a linear neural network layer, i.e. a matrix-vector multiply/add A * x + b

    Takes an input with NumInputs elements, and returns NumOutputs elements.

    LinearLayer implements the multiply in software for plain arrays,
    and CoopVecLinearLayer uses hardware acceleration using cooperative vectors.
*/
public struct LinearLayer<
    T : IReal,
    int NumInputs,
    int NumOutputs
> : IModel<T[NumInputs], T[NumOutputs]> where T.Differential : IAtomicAddable
{
    public DiffTensor<T, 2> weights;
    public DiffTensor<T, 1> biases;

    [BackwardDifferentiable, BackwardDerivative(backward)]
    public OutputType forward(InputType x)
    {
        OutputType y;
        [ForceUnroll]
        for (int row = 0; row < NumOutputs; ++row)
        {
            var sum = biases._primal[row];
            [ForceUnroll]
            for (int col = 0; col < NumInputs; ++col)
                sum += weights._primal[row, col] * x[col];

            y[row] = sum;
        }

        return y;
    }

    public void backward(inout DifferentialPair<InputType> x, OutputType.Differential grad)
    {
        var dx = InputType.dzero();
        for (int row = 0; row < NumOutputs; ++row)
        {
            biases._grad_out.add(row, grad[row]);

            [ForceUnroll]
            for (int col = 0; col < NumInputs; ++col)
            {
                weights._grad_out.add(row, col, reinterpret<T.Differential, T>(x.p[col] * reinterpret<T, T.Differential>(grad[row])));
                dx[col] = reinterpret<T.Differential, T>(reinterpret<T, T.Differential>(dx[col]) + weights._primal[row, col] * reinterpret<T, T.Differential>(grad[row]));
            }
        }
        x = diffPair(x.p, dx);
    }
}

public struct CoopVecLinearLayer<
    T : IReal,
    int NumInputs,
    int NumOutputs
> : IModel<DiffCoopVec<T, NumInputs>, DiffCoopVec<T, NumOutputs>> where T.Differential : IAtomicAddable
{
    static const CoopVecComponentType ComponentType = InputType::ComponentType;
    // D3D12 (dx::linalg) requires all matrix dimensions to be >= 4, so layers with fewer outputs
    // store a weight matrix and bias vector padded with zero rows. The padded rows only ever
    // receive zero gradients, so they stay zero.
    static const int PaddedOutputs = NumOutputs < 4 ? 4 : NumOutputs;

    public DiffTensor<T, 1> weights;
    public DiffTensor<T, 1> biases;
    // The same storage as weights/biases, bound as byte address buffers. D3D12 (dx::linalg)
    // only loads matrices and bias vectors from ByteAddressBuffer, not StructuredBuffer
    // (https://github.com/shader-slang/slang/issues/14924).
    public ByteAddressBuffer weightsData;
    public ByteAddressBuffer biasesData;

    [BackwardDifferentiable, BackwardDerivative(backward)]
    public OutputType forward(InputType x)
    {
        let y = no_diff coopVecMatMulAdd<T, PaddedOutputs>(
            x.cv, ComponentType,
            weightsData, weights._primal._offset * sizeof(T), ComponentType,
            biasesData, biases._primal._offset * sizeof(T), ComponentType,
            CoopVecMatrixLayout.TrainingOptimal, false, 0
        );
        CoopVec<T, NumOutputs> result;
        [ForceUnroll]
        for (int i = 0; i < NumOutputs; ++i)
            result[i] = y[i];
        return OutputType(result);
    }

    public void backward(inout DifferentialPair<InputType> x, OutputType gradOut)
    {
        var grad = CoopVec<T, PaddedOutputs>(T(0.0f));
        [ForceUnroll]
        for (int i = 0; i < NumOutputs; ++i)
            grad[i] = gradOut.cv[i];

        coopVecOuterProductAccumulate(grad, x.p.cv, weights._grad_out._data, weights._grad_out._offset * sizeof(T), 0, CoopVecMatrixLayout.TrainingOptimal, ComponentType);
        coopVecReduceSumAccumulate(grad, biases._grad_out._data, biases._grad_out._offset * sizeof(T));

        let dX = coopVecMatMul<T, NumInputs>(grad, ComponentType, weightsData, weights._primal._offset * sizeof(T), ComponentType, CoopVecMatrixLayout.TrainingOptimal, true, 0);

        x = diffPair(x.p, InputType(dX));
    }
}
