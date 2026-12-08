// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use arrow_array::{FixedSizeBinaryArray, Int64Array, RecordBatch};
use arrow_select::coalesce::BatchCoalescer;
use criterion::{BenchmarkId, Criterion, Throughput, criterion_group, criterion_main};
use std::hint::black_box;
use std::sync::Arc;

fn bench_coalesce(c: &mut Criterion) {
    const TARGET: usize = 8192;
    let ids =
        FixedSizeBinaryArray::try_from_iter((0..TARGET as u128).map(u128::to_le_bytes)).unwrap();
    let values = Int64Array::from_iter_values(0..TARGET as i64);
    let batch =
        RecordBatch::try_from_iter([("id", Arc::new(ids) as _), ("v", Arc::new(values) as _)])
            .unwrap();

    let mut group = c.benchmark_group("coalesce_fixed_width");
    for rows in [1, TARGET / 2, TARGET] {
        let input = batch.slice(0, rows);
        group.throughput(Throughput::Elements(rows as u64));
        group.bench_with_input(BenchmarkId::from_parameter(rows), &input, |b, input| {
            let mut coalescer = BatchCoalescer::new(input.schema(), TARGET);
            b.iter(|| {
                coalescer.push_batch(input.clone()).unwrap();
                coalescer.finish_buffered_batch().unwrap();
                black_box(coalescer.next_completed_batch().unwrap());
            });
        });
    }
    group.finish();
}

criterion_group!(benches, bench_coalesce);
criterion_main!(benches);
