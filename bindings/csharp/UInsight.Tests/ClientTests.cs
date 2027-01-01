using System.Text.Json;
using System.Text.Json.Nodes;
using Xunit;

namespace UInsight.Tests;

/// <summary>
/// Each client method against the real native library: the call is accepted, runs, and its
/// result reads back with the shape the engine produced. (Moved from the umbrella's
/// binding-tests/, which no build ran.)
/// </summary>
public class ClientTests : IDisposable
{
    private readonly InsightClient _client = new();

    public void Dispose() => _client.Dispose();

    [Fact]
    public void The_code_catalog_carries_exactly_what_the_library_sent()
    {
        var raw = UInsight.Interop.NativeLibrary.GetCodesJson();
        var codes = _client.GetCodes();
        var written = JsonSerializer.SerializeToNode(codes, InsightJson.Default.Codes);
        Assert.True(JsonNode.DeepEquals(JsonNode.Parse(raw), written), $"library: {raw}\nrecord: {written}");
        Assert.Contains(codes.Refusals, r => r.Code == "insufficient_data" && r.Fields.Contains("min"));
        Assert.Empty(codes.Violations);
    }

    [Fact]
    public void GetVersion_ReturnsNonEmpty()
    {
        var version = _client.GetVersion();
        Assert.False(string.IsNullOrEmpty(version));
    }

    [Fact]
    public void UInsightInfo_Version_ReturnsNonEmpty()
    {
        var version = UInsightInfo.Version;
        Assert.False(string.IsNullOrEmpty(version));
    }

    // ── Profiling ──

    [Fact]
    public void ProfileCsv_BasicCsv()
    {
        var csv = "name,value,active\nAlice,1.5,true\nBob,2.3,false\nCharlie,3.1,true\n";
        var result = _client.ProfileCsv(csv);

        Assert.Equal(3, result.RowCount);
        Assert.Equal(3, result.ColumnCount);
        Assert.Equal(3, result.Columns.Length);
        Assert.Equal(0u, result.Columns[0].NullCount);
    }

    [Fact]
    public void ProfileCsvFile_ReadsTheFileAndCarriesTheEngineRefusal()
    {
        var path = Path.GetTempFileName();
        try
        {
            File.WriteAllText(path, "name,value\nAlice,1.5\nBob,2.3\n");
            var result = _client.ProfileCsvFile(path);
            Assert.Equal(2, result.RowCount);
            Assert.Equal(2, result.ColumnCount);

            File.WriteAllText(path, "a,b\n1,2\n3\n");
            var e = Assert.Throws<InsightException>(() => _client.ProfileCsvFile(path));
            Assert.NotNull(e.ErrorCode);
            Assert.Contains("3", e.Message);
        }
        finally
        {
            File.Delete(path);
        }
    }

    [Fact]
    public void ProfileCsv_UndefinedStatisticsAreNull()
    {
        // One row: the value column has a mean but no standard deviation;
        // the text column has neither.
        var result = _client.ProfileCsv("name,value\nAlice,1.5\n");

        var name = result.Columns[0];
        Assert.Null(name.Mean);
        Assert.Null(name.StdDev);
        var value = result.Columns[1];
        Assert.Equal(1.5, value.Mean);
        Assert.Equal(1.5, value.Min);
        Assert.Null(value.StdDev);
    }

    // ── Clustering ──

    [Fact]
    public void KMeans_TwoClusters()
    {
        var data = new double[,]
        {
            { 0, 0 }, { 0.5, 0.5 }, { 1, 0 },
            { 10, 10 }, { 10.5, 10.5 }, { 11, 10 }
        };

        var result = _client.KMeans(data, k: 2);

        Assert.Equal(2u, result.K);
        Assert.Equal(6, result.Labels.Length);
        Assert.True(result.Wcss > 0);
        Assert.True(result.Iterations > 0);
        // First 3 and last 3 should be in different clusters
        Assert.Equal(result.Labels[0], result.Labels[1]);
        Assert.Equal(result.Labels[3], result.Labels[4]);
        Assert.NotEqual(result.Labels[0], result.Labels[3]);
    }

    [Fact]
    public void MiniBatchKMeans_TwoClusters()
    {
        var data = new double[,]
        {
            { 0, 0 }, { 0.5, 0.5 }, { 1, 0 },
            { 10, 10 }, { 10.5, 10.5 }, { 11, 10 }
        };

        var result = _client.MiniBatchKMeans(data, k: 2, batchSize: 4);

        Assert.Equal(2u, result.K);
        Assert.Equal(6, result.Labels.Length);
    }

    [Fact]
    public void Dbscan_TwoClusters()
    {
        var data = new double[,]
        {
            { 0, 0 }, { 0.5, 0.5 }, { 1, 0 },
            { 10, 10 }, { 10.5, 10.5 }, { 11, 10 }
        };

        var result = _client.Dbscan(data, epsilon: 2.0, minSamples: 2);

        Assert.Equal(2u, result.NClusters);
        Assert.Equal(0u, result.NoiseCount);
        Assert.Equal(6, result.Labels.Length);
    }

    [Fact]
    public void Hierarchical_Ward()
    {
        var data = new double[,]
        {
            { 0, 0 }, { 1, 1 },
            { 10, 10 }, { 11, 11 }
        };

        var result = _client.Hierarchical(data, Linkage.Ward, nClusters: 2);

        Assert.Equal(2u, result.NClusters);
        Assert.Equal(4, result.Labels.Length);
    }

    [Fact]
    public void Hdbscan_BasicTest()
    {
        var data = new double[,]
        {
            { 0, 0 }, { 0.1, 0.1 }, { 0.2, 0 }, { 0, 0.2 }, { 0.1, 0 },
            { 10, 10 }, { 10.1, 10.1 }, { 10.2, 10 }, { 10, 10.2 }, { 10.1, 10 }
        };

        var result = _client.Hdbscan(data, minClusterSize: 3, minSamples: 2);

        Assert.True(result.NClusters >= 1);
        Assert.Equal(10, result.Labels.Length);
        Assert.Equal(10, result.Probabilities.Length);
    }

    [Fact]
    public void GapStatistic_FindsOptimalK()
    {
        var data = new double[,]
        {
            { 0, 0 }, { 0.5, 0.5 }, { 1, 0 },
            { 10, 10 }, { 10.5, 10.5 }, { 11, 10 }
        };

        var result = _client.GapStatistic(data, kMin: 1, kMax: 4, nRefs: 5, seed: 42);

        Assert.True(result.BestK >= 1 && result.BestK <= 4);
        Assert.Equal([1u, 2u, 3u, 4u], result.KValues);
        Assert.Equal(4, result.GapValues.Length);
        Assert.Equal(4, result.StdErrors.Length);
        Assert.Equal(RuleOfTibshirani(result), result.BestK);
    }

    // The values are those of the K they stand beside: the K the rule picks from them is the K reported.
    [Fact]
    public void GapStatistic_ValuesAreThoseOfTheirK()
    {
        var random = new Random(7);
        var data = new double[90, 2];
        for (int i = 0; i < 90; i++)
        {
            data[i, 0] = 20 * (i % 3) + random.NextDouble();
            data[i, 1] = 20 * (i % 3 == 1 ? 1 : 0) + random.NextDouble();
        }

        var result = _client.GapStatistic(data, kMin: 2, kMax: 7, nRefs: 10, seed: 42);

        Assert.Equal([2u, 3u, 4u, 5u, 6u, 7u], result.KValues);
        Assert.Equal(6, result.GapValues.Length);
        Assert.Equal(3u, result.BestK);
        Assert.Equal(RuleOfTibshirani(result), result.BestK);
        Assert.True(result.GapValues[1] > result.GapValues[0]);
        Assert.All(result.StdErrors, s => Assert.InRange(s, 0, 1));
    }

    /// <summary>The smallest K with Gap(K) >= Gap(K+1) - s(K+1), else the largest.</summary>
    private static uint RuleOfTibshirani(GapStatResult r)
    {
        for (int i = 0; i + 1 < r.KValues.Length; i++)
            if (r.GapValues[i] >= r.GapValues[i + 1] - r.StdErrors[i + 1])
                return r.KValues[i];
        return r.KValues[^1];
    }

    // ── PCA ──

    [Fact]
    public void Pca_ExplainedVariance()
    {
        var data = new double[,]
        {
            { 1, 2, 3 }, { 4, 5, 6 }, { 7, 8, 9 },
            { 2, 3, 4 }, { 5, 6, 7 }, { 8, 9, 10 }
        };

        var result = _client.Pca(data, nComponents: 2);

        Assert.Equal(2u, result.NComponents);
        Assert.Equal(2, result.ExplainedVariance.Length);
        // First component should explain most variance
        Assert.True(result.ExplainedVariance[0] > result.ExplainedVariance[1]);
    }

    // ── Anomaly Detection ──

    // 40 rows on a small grid, the outliers at rows 6, 21 and 39: none at a multiple of four, one at the end.
    private static readonly int[] OutlierRows = [6, 21, 39];

    private static double[,] RowsWithOutliers()
    {
        var data = new double[40, 2];
        for (int i = 0; i < 40; i++)
        {
            data[i, 0] = i % 7 + 0.01 * i;
            data[i, 1] = i % 5 - 0.01 * i;
        }
        data[6, 0] = 90; data[6, 1] = -80;
        data[21, 0] = -85; data[21, 1] = -95;
        data[39, 0] = 10; data[39, 1] = 120;
        return data;
    }

    private static int[] Flagged(byte[] flags) =>
        Enumerable.Range(0, flags.Length).Where(i => flags[i] != 0).ToArray();

    [Fact]
    public void AnomalyFlags_StandAtTheRowsWhoseScoreIsPastTheThreshold()
    {
        var data = RowsWithOutliers();

        var forest = _client.IsolationForest(data, nEstimators: 100, contamination: 0.075, seed: 42);
        Assert.Equal(OutlierRows, Flagged(forest.Anomalies));
        Assert.Equal((uint)OutlierRows.Length, forest.AnomalyCount);

        var lof = _client.Lof(data, k: 10, threshold: 3);
        Assert.Equal(OutlierRows, Flagged(lof.Anomalies));
        Assert.Equal(Enumerable.Range(0, 40).Where(i => lof.Scores[i] > lof.Threshold), Flagged(lof.Anomalies));
        Assert.Equal((uint)OutlierRows.Length, lof.AnomalyCount);

        var mahalanobis = _client.Mahalanobis(data, quantile: 0.975);
        Assert.Equal(OutlierRows, Flagged(mahalanobis.Anomalies));
        Assert.Equal((uint)OutlierRows.Length, mahalanobis.OutlierCount);
    }

    [Fact]
    public void IsolationForest_DetectsOutlier()
    {
        var data = new double[,]
        {
            { 1, 1 }, { 1.1, 1.1 }, { 0.9, 0.9 },
            { 1.2, 0.8 }, { 0.8, 1.2 },
            { 100, 100 } // outlier
        };

        var result = _client.IsolationForest(data, nEstimators: 100, contamination: 0.2, seed: 42);

        Assert.Equal(6, result.Scores.Length);
        Assert.Equal(6, result.Anomalies.Length);
        Assert.True(result.AnomalyCount >= 1);
    }

    [Fact]
    public void Lof_DetectsOutlier()
    {
        var data = new double[,]
        {
            { 1, 1 }, { 1.1, 1.1 }, { 0.9, 0.9 },
            { 1.2, 0.8 }, { 0.8, 1.2 },
            { 100, 100 } // outlier
        };

        var result = _client.Lof(data, k: 3, threshold: 1.5);

        Assert.Equal(6, result.Scores.Length);
        Assert.Equal(6, result.Anomalies.Length);
    }

    [Fact]
    public void UnivariateOutliers_names_the_far_value_and_its_scale()
    {
        double[] data = [1, 2, double.NaN, 3, 2.5, 100, 2, 3, 2, 1.5, 2.2];
        foreach (var method in new[] { OutlierMethodKind.Iqr, OutlierMethodKind.ModifiedZScore, OutlierMethodKind.Hampel })
        {
            var found = _client.UnivariateOutliers(data, method);
            Assert.Equal(method, found.Method);
            Assert.Equal([5], found.Indices);
            Assert.Single(found.Scores);
            Assert.InRange(found.Center, found.LowerFence, found.UpperFence);
            Assert.Equal(method == OutlierMethodKind.Iqr ? OutlierScale.Iqr : OutlierScale.Mad, found.Scale);
        }

        // mean ± 3 standard deviations, and the far value widens its own fence past itself
        var z = _client.UnivariateOutliers([1, 2, 3], OutlierMethodKind.ZScore);
        Assert.Empty(z.Indices);
        Assert.Equal((-1.0, 5.0, 2.0, 1.0), (z.LowerFence, z.UpperFence, z.Center, z.Spread));
        Assert.Equal(OutlierScale.StandardDeviation, z.Scale);
    }

    [Fact]
    public void UnivariateOutliers_of_mostly_equal_values_are_only_the_far_ones()
    {
        var counts = new double[30];
        (counts[3], counts[9]) = (500, 1);
        foreach (var method in new[] { OutlierMethodKind.Iqr, OutlierMethodKind.ModifiedZScore, OutlierMethodKind.Hampel })
        {
            var found = _client.UnivariateOutliers(counts, method);
            Assert.Equal([3], found.Indices);
            Assert.Equal(OutlierScale.MeanAbsoluteDeviation, found.Scale);
        }
    }

    [Fact]
    public void UnivariateOutliers_refuses_what_has_no_scale()
    {
        Assert.Equal("degenerate_data",
            Assert.Throws<InsightException>(() => _client.UnivariateOutliers([4, 4, 4, 4])).ErrorCode);
        Assert.Equal("insufficient_data",
            Assert.Throws<InsightException>(() => _client.UnivariateOutliers([1, double.NaN, 2])).ErrorCode);
        Assert.Equal("insufficient_data",
            Assert.Throws<InsightException>(() => _client.UnivariateOutliers([])).ErrorCode);
        Assert.Equal("unknown_option",
            Assert.Throws<InsightException>(() => _client.UnivariateOutliers([1, 2, 3], (OutlierMethodKind)9)).ErrorCode);
    }

    [Fact]
    public void Mahalanobis_DetectsOutlier()
    {
        // Need enough data points for covariance matrix
        var data = new double[,]
        {
            { 1, 1 }, { 1.1, 1.1 }, { 0.9, 0.9 },
            { 1.2, 0.8 }, { 0.8, 1.2 }, { 1.0, 1.05 },
            { 0.95, 0.95 }, { 1.15, 1.1 }, { 0.85, 1.0 },
            { 100, 100 } // outlier
        };

        var result = _client.Mahalanobis(data, quantile: 0.975);

        Assert.Equal(10, result.Distances.Length);
        Assert.Equal(10, result.Anomalies.Length);
        Assert.True(result.OutlierCount >= 1);
    }

    // ── Statistical Analysis ──

    [Fact]
    public void Correlation_Matrix()
    {
        var data = new double[,]
        {
            { 1, 2 }, { 2, 4 }, { 3, 6 },
            { 4, 8 }, { 5, 10 }
        };

        var result = _client.Correlation(data);

        Assert.Equal(2u, result.NVars);
        Assert.Equal(2, result.Matrix.GetLength(0));
        Assert.Equal(2, result.Matrix.GetLength(1));
        // Diagonal should be 1.0
        Assert.Equal(1.0, result.Matrix[0, 0], 5);
        Assert.Equal(1.0, result.Matrix[1, 1], 5);
        // Perfect positive correlation
        Assert.True(result.Matrix[0, 1] > 0.99);
    }

    [Fact]
    public void Regression_LinearFit()
    {
        var x = new double[] { 1, 2, 3, 4, 5 };
        var y = new double[] { 2, 4, 6, 8, 10 }; // y = 2x

        var result = _client.Regression(x, y);

        Assert.True(Math.Abs(result.Slope - 2.0) < 0.01);
        Assert.True(Math.Abs(result.Intercept) < 0.01);
        Assert.True(result.RSquared > 0.99);
    }

    [Fact]
    public void CramersV_ContingencyTable()
    {
        // 2x2 contingency table
        var table = new double[,]
        {
            { 10, 20 },
            { 20, 40 }
        };

        var result = _client.CramersV(table);

        Assert.True(result.V >= 0 && result.V <= 1);
        Assert.True(result.ChiSquared >= 0);
    }

    // ── Distribution ──

    [Fact]
    public void Distribution_NormalityTest()
    {
        // Approximately normal data
        var data = Enumerable.Range(0, 100)
            .Select(i => (i - 50.0) * 0.2)
            .ToArray();

        var result = _client.Distribution(data, significanceLevel: 0.05);

        Assert.Equal(100u, result.N);
        Assert.True(result.KsStatistic >= 0);
        Assert.True(result.KsPValue >= 0 && result.KsPValue <= 1);
        Assert.True(result.SwStatistic >= 0);
    }

    // ── Feature Importance ──

    [Fact]
    public void FeatureImportance_Scores()
    {
        var data = new double[,]
        {
            { 1, 100, 0.1 }, { 2, 200, 0.2 }, { 3, 300, 0.3 },
            { 4, 400, 0.4 }, { 5, 500, 0.5 }, { 6, 600, 0.6 },
            { 7, 700, 0.7 }, { 8, 800, 0.8 }, { 9, 900, 0.9 },
            { 10, 1000, 1.0 }
        };

        var result = _client.FeatureImportance(data);

        Assert.Equal(3, result.Scores.Length);
        Assert.True(result.ConditionNumber > 0);
    }

    [Fact]
    public void AnovaSelect_FeatureSelection()
    {
        // Column 0 says nothing, column 1 separates the classes, column 2
        // separates them perfectly (constant within each class).
        var data = new double[,]
        {
            { 10.0, 1.0, 1.0 }, { 10.1, 1.1, 1.0 }, { 9.9, 0.9, 1.0 },
            { 10.0, 5.0, 2.0 }, { 10.1, 5.1, 2.0 }, { 9.9, 4.9, 2.0 },
            { 10.0, 9.0, 3.0 }, { 10.1, 9.1, 3.0 }, { 9.9, 8.9, 3.0 }
        };
        var target = new uint[] { 0, 0, 0, 1, 1, 1, 2, 2, 2 };

        var result = _client.AnovaSelect(data, target, significanceLevel: 0.05);

        // Sorted by p-value; each entry keeps its column.
        Assert.Equal(new uint[] { 2, 1, 0 }, result.Features.Select(f => f.Index).ToArray());
        Assert.True(double.IsPositiveInfinity(result.Features[0].FStatistic));
        Assert.Equal(0.0, result.Features[0].PValue);
        Assert.True(result.Features[1].PValue < 0.05);
    }

    /// <summary>
    /// A target that is not one value per row is refused before the native call, which would
    /// otherwise read past the end of the array.
    /// </summary>
    [Fact]
    public void A_target_shorter_than_the_data_is_refused()
    {
        var data = new double[,] { { 1.0 }, { 2.0 }, { 3.0 }, { 4.0 }, { 5.0 }, { 6.0 } };
        Assert.Throws<ArgumentException>(() => _client.AnovaSelect(data, [0, 0, 1, 1]));
        Assert.Throws<ArgumentException>(() => _client.MutualInfo(data, [0, 0, 1, 1]));
        Assert.Throws<ArgumentException>(() => _client.PermutationImportance(data, [1.0, 2.0]));
    }

    [Fact]
    public void MutualInfo_FeatureRanking()
    {
        var data = new double[,]
        {
            { 1.0, 10.0 }, { 1.1, 10.1 }, { 0.9, 9.9 },
            { 5.0, 10.0 }, { 5.1, 10.1 }, { 4.9, 9.9 },
            { 9.0, 10.0 }, { 9.1, 10.1 }, { 8.9, 9.9 }
        };
        var target = new uint[] { 0, 0, 0, 1, 1, 1, 2, 2, 2 };

        var result = _client.MutualInfo(data, target, nBins: 3);

        Assert.True(result.Features.Length > 0);
    }

    [Fact]
    public void PermutationImportance_Regression()
    {
        var data = new double[,]
        {
            { 1, 0.1 }, { 2, 0.2 }, { 3, 0.3 },
            { 4, 0.4 }, { 5, 0.5 }, { 6, 0.6 },
            { 7, 0.7 }, { 8, 0.8 }, { 9, 0.9 },
            { 10, 1.0 }
        };
        var target = new double[] { 2, 4, 6, 8, 10, 12, 14, 16, 18, 20 };

        var result = _client.PermutationImportance(data, target, nRepeats: 3, seed: 42);

        Assert.True(result.Features.Length > 0);
        Assert.True(result.BaselineScore != 0);
    }

    // ── Empty input ──

    [Fact]
    public void An_empty_series_is_refused_as_empty_not_as_a_null_pointer()
    {
        // .NET pins an empty array to a null pointer.
        var ex = Assert.Throws<InsightException>(() => _client.Distribution([]));
        Assert.Equal("empty_input", ex.ErrorCode);
        Assert.Equal("data", ex.Parameter);
    }

    // ── Error Handling ──

    [Fact]
    public void InsightException_OnInvalidInput()
    {
        // KMeans with k=0 should fail
        var data = new double[,] { { 1, 2 }, { 3, 4 } };
        var ex = Assert.Throws<InsightException>(() =>
        {
            _client.KMeans(data, k: 0);
        });
        Assert.Equal(InsightErrorCategory.InvalidParameter, ex.Category);
        Assert.Equal("parameter_out_of_range", ex.ErrorCode);
        Assert.Equal("k", ex.Parameter);
        Assert.Null(ex.Index);
    }
}
