//! Native integration exercised by tests/test_inference.py with its exported model.
mod support;
use continugo_rules::{Board, Game, Spot};
use continugo_train::inference::{
    Evaluator, InferenceDevice, InferenceOutput, OnnxEvaluator,
    batching::{BatchingConfig, BatchingWorker},
};
use std::{path::PathBuf, sync::Barrier, time::Duration};

#[test]
fn batch_size_validation_has_no_fixed_ceiling() {
    for (max_batch, valid) in [(0, false), (1, true), (32, true), (128, true)] {
        let config = BatchingConfig {
            max_batch,
            max_wait: Duration::from_millis(2),
        };
        assert_eq!(config.validate().is_ok(), valid);
    }
}

#[test]
#[ignore = "requires CONTINUGO_TEST_MODEL and ORT_DYLIB_PATH; run by Python inference tests"]
fn native_batches_above_32_positions() {
    let model = PathBuf::from(std::env::var_os("CONTINUGO_TEST_MODEL").unwrap());
    let device = if std::env::var("CONTINUGO_TEST_DEVICE").as_deref() == Ok("cuda") {
        InferenceDevice::Cuda
    } else {
        InferenceDevice::Cpu
    };
    let mut evaluator = OnnxEvaluator::load(&model, None, 1, device).unwrap();
    evaluator.configure_features(4, 0).unwrap();
    let root = Game::new(Board::new(9).unwrap());
    let games: Vec<_> = (0..33)
        .map(|i| {
            root.play(Spot {
                x: 100 + 20 * i,
                y: 250,
            })
            .unwrap()
        })
        .collect();
    let queries: Vec<_> = games.iter().map(|game| (game, true)).collect();
    let batch = evaluator.evaluate_batch(&queries).unwrap();
    assert_eq!(batch.len(), 33);
    assert_eq!(evaluator.stats.encoder_positions, 33);
    assert_eq!(evaluator.stats.encoder_max_batch, 33);
    assert_eq!(evaluator.stats.scorer_max_batch, 33);
    for i in [0, 32] {
        let InferenceOutput::Policy(actual) = &batch[i] else {
            panic!("policy expected");
        };
        let expected = evaluator.evaluate(&games[i]).unwrap();
        close(actual.value, expected.value);
        assert_eq!(actual.legal, expected.legal);
        for (&a, &b) in actual.logits.iter().zip(&expected.logits) {
            if a.is_finite() {
                close(f64::from(a), f64::from(b));
            } else {
                assert_eq!(a, b);
            }
        }
    }
}

#[test]
#[ignore = "requires CONTINUGO_TEST_MODEL and ORT_DYLIB_PATH; run by Python inference tests"]
fn arena_shares_models_and_drains_both_pipelines() {
    use continugo_train::selfplay::{
        Engine, SelfplayConfig, arena::generate_arena, parallel::ParallelConfig,
    };
    let model = PathBuf::from(std::env::var_os("CONTINUGO_TEST_MODEL").unwrap());
    let device = if std::env::var("CONTINUGO_TEST_DEVICE").as_deref() == Ok("cuda") {
        InferenceDevice::Cuda
    } else {
        InferenceDevice::Cpu
    };
    let load = || {
        let mut evaluator = OnnxEvaluator::load(&model, None, 1, device).unwrap();
        evaluator.configure_features(2, 1 << 30).unwrap();
        evaluator
    };
    let mut config = SelfplayConfig {
        engine: Engine::Neural,
        max_moves: 2,
        komi: 7.0,
        komi_stddev: 0.0,
        search: support::search_config(),
        policy_search: None,
    };
    config.search.simulations = 2;
    config.search.useless_move_penalty_points = 0.5;
    let options = ParallelConfig {
        games: 4,
        seed: 7,
        concurrent_games: 4,
        batching: BatchingConfig {
            max_batch: 4,
            max_wait: Duration::from_millis(2),
        },
    };
    // Both neural-vs-reference and two-network matches must shut down even
    // when one model's final partial batch has fewer requests than its cap.
    for neural_opponent in [false, true] {
        let mut ordinals = Vec::new();
        let stats = generate_arena(
            &[Board::new(9).unwrap()],
            &config,
            Some(load()),
            neural_opponent.then(load),
            1,
            options,
            |ordinal, record, _| {
                assert!(record.sgf.contains("neural-"));
                ordinals.push(ordinal);
                Ok(())
            },
        )
        .unwrap();
        ordinals.sort_unstable();
        assert_eq!(ordinals, vec![1, 2, 3, 4]);
        assert_eq!(stats.len(), if neural_opponent { 2 } else { 1 });
        for stats in stats {
            assert!(stats.encoder_positions > 0);
            assert!(stats.encoder_max_batch <= 2);
        }
    }
    let error = generate_arena(
        &[Board::new(9).unwrap()],
        &config,
        Some(load()),
        Some(load()),
        0,
        options,
        |_, _, _| Err("output failed".into()),
    )
    .unwrap_err();
    assert_eq!(error, "output failed");
}

#[test]
#[ignore = "requires CONTINUGO_TEST_MODEL and ORT_DYLIB_PATH; run by Python inference tests"]
fn selfplay_stop_drains_admitted_games_without_starting_the_queue() {
    use continugo_train::selfplay::{
        Engine, SelfplayConfig,
        parallel::{ParallelConfig, generate_parallel_with_stop},
    };
    use std::sync::atomic::{AtomicUsize, Ordering};

    let model = PathBuf::from(std::env::var_os("CONTINUGO_TEST_MODEL").unwrap());
    let device = if std::env::var("CONTINUGO_TEST_DEVICE").as_deref() == Ok("cuda") {
        InferenceDevice::Cuda
    } else {
        InferenceDevice::Cpu
    };
    let config = SelfplayConfig {
        engine: Engine::Neural,
        max_moves: 2,
        komi: 7.0,
        komi_stddev: 0.0,
        search: support::search_config(),
        policy_search: None,
    };
    for admitted in [0, 4] {
        let mut evaluator = OnnxEvaluator::load(&model, None, 1, device).unwrap();
        evaluator.configure_features(2, 1 << 30).unwrap();
        let admissions = AtomicUsize::new(0);
        let mut indices = Vec::new();
        generate_parallel_with_stop(
            &[Board::new(9).unwrap()],
            &config,
            evaluator,
            ParallelConfig {
                games: 20,
                seed: 7,
                concurrent_games: 4,
                batching: BatchingConfig {
                    max_batch: 4,
                    max_wait: Duration::from_millis(2),
                },
            },
            || admissions.fetch_add(1, Ordering::SeqCst) >= admitted,
            |index, record, _| {
                assert_eq!(record.metadata.seed, 7 + u64::from(index));
                assert_eq!(record.metadata.policies.len(), 2);
                indices.push(index);
                Ok(())
            },
        )
        .unwrap();
        indices.sort_unstable();
        assert_eq!(indices, (0..admitted as u32).collect::<Vec<_>>());
    }
}

#[test]
#[ignore = "requires CONTINUGO_TEST_MODEL and ORT_DYLIB_PATH; run by Python inference tests"]
fn per_search_cells_share_contexts_but_not_policy_selection() {
    let model = PathBuf::from(std::env::var_os("CONTINUGO_TEST_MODEL").unwrap());
    let device = if std::env::var("CONTINUGO_TEST_DEVICE").as_deref() == Ok("cuda") {
        InferenceDevice::Cuda
    } else {
        InferenceDevice::Cpu
    };
    let mut evaluator = OnnxEvaluator::load(&model, None, 1, device).unwrap();
    evaluator.configure_features(2, 1 << 30).unwrap();
    let game = Game::new(Board::new(9).unwrap());
    let mut expected = Vec::new();
    for (noise, exploration) in [(false, 8), (true, 16)] {
        let before = evaluator.stats.selected_cells;
        expected.push(
            evaluator
                .evaluate_search(&game, 17, noise, Some(32), Some(exploration))
                .unwrap(),
        );
        assert_eq!(
            evaluator.stats.selected_cells - before,
            (32 + exploration) as u64
        );
    }
    assert_eq!(evaluator.stats.encoder_positions, 1);
    let clean = evaluator
        .evaluate_search(&game, 17, false, Some(32), Some(8))
        .unwrap();
    assert_eq!(clean.logits, expected[0].logits);
    let (worker, client) = BatchingWorker::new(
        evaluator,
        BatchingConfig {
            max_batch: 2,
            max_wait: Duration::from_millis(2),
        },
        4,
    )
    .unwrap();
    let barrier = Barrier::new(3);
    std::thread::scope(|scope| {
        let worker = scope.spawn(|| worker.run());
        let mut handles = Vec::new();
        for (noise, exploration) in [(false, 8), (true, 16)] {
            let mut client = client.clone();
            let game = &game;
            let barrier = &barrier;
            handles.push(scope.spawn(move || {
                barrier.wait();
                client
                    .evaluate_search(game, 17, noise, Some(32), Some(exploration))
                    .unwrap()
            }));
        }
        drop(client);
        barrier.wait();
        for (handle, expected) in handles.into_iter().zip(expected) {
            let actual = handle.join().unwrap();
            assert_eq!(actual.legal, expected.legal);
            for (&a, &b) in actual.logits.iter().zip(&expected.logits) {
                if a.is_finite() {
                    close(f64::from(a), f64::from(b));
                } else {
                    assert_eq!(a, b);
                }
            }
        }
        let stats = worker.join().unwrap();
        assert_eq!(stats.encoder_positions, 1);
        assert_eq!(stats.requests, 2);
    });
}

fn close(a: f64, b: f64) {
    assert!((a - b).abs() <= 1e-5 * (1.0 + a.abs()), "{a} != {b}");
}

#[test]
#[ignore = "requires CONTINUGO_TEST_MODEL and ORT_DYLIB_PATH; run by Python inference tests"]
fn native_batch_parity_and_worker_lifecycle() {
    let model = PathBuf::from(std::env::var_os("CONTINUGO_TEST_MODEL").unwrap());
    let device = if std::env::var("CONTINUGO_TEST_DEVICE").as_deref() == Ok("cuda") {
        InferenceDevice::Cuda
    } else {
        InferenceDevice::Cpu
    };
    let mut evaluator = OnnxEvaluator::load(&model, None, 1, device).unwrap();
    evaluator.configure_features(4, 1 << 30).unwrap();
    let mut games = Vec::new();
    for size in [9, 13, 19] {
        let game = Game::new(Board::new(size).unwrap())
            .play(Spot { x: 200, y: 200 })
            .unwrap();
        games.push(game.clone());
        games.push(game.play(Spot { x: 500, y: 500 }).unwrap());
    }
    let singles: Vec<_> = games
        .iter()
        .map(|g| evaluator.evaluate(g).unwrap())
        .collect();
    evaluator.configure_features(4, 1 << 30).unwrap();
    evaluator.stats = Default::default();
    evaluator.profile_coarse = true;
    let queries: Vec<_> = games
        .iter()
        .map(|g| (g, true))
        .chain(games.iter().map(|g| (g, false)))
        .collect();
    let batch = evaluator.evaluate_batch(&queries).unwrap();
    assert_eq!(evaluator.stats.encoder_positions, 6); // duplicate queries coalesced
    assert_eq!(evaluator.stats.coarse_stages.positions, 6);
    assert_eq!(evaluator.stats.coarse_stages.stones, 9);
    assert_eq!(evaluator.stats.coarse_stages.preparation.calls, 6);
    assert_eq!(evaluator.stats.coarse_stages.liberty_spans.calls, 9);
    assert_eq!(
        evaluator.stats.coarse_stages.capturability.calls,
        if evaluator.feature_schema() == 4 {
            9
        } else {
            0
        }
    );
    assert_eq!(evaluator.stats.encoder_max_batch, 2);
    assert_eq!(evaluator.stats.scorer_max_batch, 2);
    assert_eq!(evaluator.stats.calls, 6);
    assert_eq!(evaluator.stats.value_calls, 6);
    for ((actual, expected), value) in batch[..6].iter().zip(&singles).zip(&batch[6..]) {
        let InferenceOutput::Policy(actual) = actual else {
            panic!("policy expected")
        };
        let InferenceOutput::Value(value) = value else {
            panic!("value expected")
        };
        close(actual.value, expected.value);
        close(value.value, expected.value);
        close(value.score, expected.score);
        close(actual.score, expected.score);
        close(value.score_stdev, expected.score_stdev);
        close(actual.score_stdev, expected.score_stdev);
        let owned = actual
            .ownership
            .as_ref()
            .expect("export includes ownership");
        let reference = expected.ownership.as_ref().unwrap();
        assert_eq!(owned.len(), reference.len());
        assert_eq!(owned.len().isqrt().pow(2), owned.len());
        for (&a, &b) in owned.iter().zip(reference.iter()) {
            close(f64::from(a), f64::from(b));
        }
        assert_eq!(actual.legal, expected.legal);
        assert_eq!(actual.logits.len(), 1_000_001);
        for (&a, &b) in actual.logits.iter().zip(&expected.logits) {
            if a.is_finite() {
                close(f64::from(a), f64::from(b));
            } else {
                assert_eq!(a, b);
            }
        }
    }
    // An odd final coordinate chunk and the aggregate-row cap (B > 4) must
    // preserve every action's row, including neighboring/chunk-boundary IDs.
    let wide_queries: Vec<_> = (0..6).map(|i| (&games[i % 2], true)).collect();
    let wide = evaluator.evaluate_batch(&wide_queries).unwrap();
    assert_eq!(evaluator.stats.scorer_max_batch, 6);
    for (i, actual) in wide.iter().enumerate() {
        let InferenceOutput::Policy(actual) = actual else {
            panic!("policy expected")
        };
        for (&a, &b) in actual.logits.iter().zip(&singles[i % 2].logits) {
            if a.is_finite() {
                close(f64::from(a), f64::from(b));
            } else {
                assert_eq!(a, b);
            }
        }
    }
    // Test exploratory domains explicitly: default/rated play is now top-only.
    let seeded = evaluator
        .evaluate_search(&games[0], 17, false, Some(32), Some(16))
        .unwrap();
    let another = evaluator
        .evaluate_search(&games[0], 42, false, Some(32), Some(16))
        .unwrap();
    assert_ne!(seeded.legal, another.legal);
    let repeat = evaluator
        .evaluate_search(&games[0], 17, false, Some(32), Some(16))
        .unwrap();
    assert_eq!(seeded.legal, repeat.legal);
    assert_eq!(seeded.logits, repeat.logits);
    let before_noise = evaluator.stats.encoder_positions;
    let noisy = evaluator
        .evaluate_search(&games[0], 17, true, Some(32), Some(16))
        .unwrap();
    let noisy_repeat = evaluator
        .evaluate_search(&games[0], 17, true, Some(32), Some(16))
        .unwrap();
    assert_eq!(noisy.legal, noisy_repeat.legal);
    assert_eq!(noisy.logits, noisy_repeat.logits);
    assert_ne!(noisy.logits, seeded.logits);
    // For shared candidates in one cell, coarse weights/noise cancel:
    // fine conditional log odds must be divided by the root temperature.
    let resolution = continugo_train::features::resolution(
        games[0].board().diameter(),
        evaluator.samples_per_diameter(),
    )
    .unwrap();
    let temperature = 1.1
        + 0.15 * 0.5_f64.powf(games[0].record().len() as f64 / f64::from(games[0].board().size()));
    let mut first = vec![None; resolution * resolution];
    let mut pairs = 0;
    for id in 0..1_000_000 {
        if seeded.logits[id].is_finite() && noisy.logits[id].is_finite() {
            let cell = continugo_train::cells::cell(id as u32, resolution);
            if let Some(previous) = first[cell] {
                close(
                    f64::from(noisy.logits[id]) - f64::from(noisy.logits[previous]),
                    (f64::from(seeded.logits[id]) - f64::from(seeded.logits[previous]))
                        / temperature,
                );
                pairs += 1;
            } else {
                first[cell] = Some(id);
            }
        }
    }
    assert!(pairs > 0);
    // Root temperature includes pass; placement-only noise and candidate
    // selection must preserve that tempered global pass probability.
    assert_ne!(noisy.logits[1_000_000], seeded.logits[1_000_000]);
    let other_noise = evaluator
        .evaluate_search(&games[0], 42, true, Some(32), Some(16))
        .unwrap();
    assert_eq!(noisy.logits[1_000_000], other_noise.logits[1_000_000]);
    assert_ne!(noisy.logits, other_noise.logits);
    // Neither temperature nor noise contaminates cached logits or triggers
    // another encoder pass (ordinary roots/descendants/evaluation use this path).
    let clean = evaluator
        .evaluate_search(&games[0], 17, false, Some(32), Some(16))
        .unwrap();
    assert_eq!(clean.logits, seeded.logits);
    assert_eq!(before_noise, evaluator.stats.encoder_positions);
    let before = evaluator.stats.encoder_positions;
    let cached = evaluator
        .evaluate_batch(&[(&games[0], false), (&games[1], false)])
        .unwrap();
    assert_eq!(cached.len(), 2);
    assert_eq!(before, evaluator.stats.encoder_positions);
    let terminal = games[0].pass().unwrap().pass().unwrap();
    assert!(
        evaluator
            .evaluate_batch(&[(&terminal, false)])
            .unwrap_err()
            .contains("finished")
    );
    assert!(
        evaluator
            .evaluate_batch(&vec![(&games[0], false); 33])
            .unwrap_err()
            .contains("32")
    );
    assert!(evaluator.evaluate_batch(&[]).unwrap().is_empty());

    evaluator.configure_features(4, 0).unwrap();
    evaluator.stats = Default::default();
    evaluator
        .evaluate_batch(&[(&games[0], false), (&games[0], false)])
        .unwrap();
    assert_eq!(evaluator.stats.encoder_positions, 1);
    assert_eq!(evaluator.stats.coarse_stages.positions, 1);
    assert_eq!(evaluator.stats.cache_entries, 0);
    let variants: Vec<_> = (0..6)
        .map(|i| {
            games[0]
                .play(Spot {
                    x: 400 + 15 * i,
                    y: 600,
                })
                .unwrap()
        })
        .collect();
    let values: Vec<_> = variants
        .iter()
        .map(|g| evaluator.value(g).unwrap())
        .collect();
    evaluator.stats = Default::default();
    let queries: Vec<_> = variants.iter().map(|g| (g, false)).collect();
    let batched_values = evaluator.evaluate_batch(&queries).unwrap();
    assert_eq!(evaluator.stats.encoder_max_batch, 6);
    assert_eq!(evaluator.stats.calls, 0);
    for (actual, expected) in batched_values.iter().zip(values) {
        let InferenceOutput::Value(actual) = actual else {
            panic!("value expected")
        };
        close(actual.value, expected);
    }

    evaluator.configure_features(4, 1 << 30).unwrap();
    evaluator.stats = Default::default();
    let (worker, mut client) = BatchingWorker::new(
        evaluator,
        BatchingConfig {
            max_batch: 4,
            max_wait: Duration::from_millis(20),
        },
        4,
    )
    .unwrap();
    let barrier = Barrier::new(3);
    let stats = std::thread::scope(|scope| {
        let worker = scope.spawn(|| worker.run());
        // Partial batch must finish despite there being no other active client.
        close(client.value(&games[0]).unwrap(), singles[0].value);
        // A hit requires no encoder or full policy work.
        close(client.value(&games[0]).unwrap(), singles[0].value);
        assert!(client.value(&terminal).unwrap_err().contains("finished"));
        let actual = client
            .evaluate_search(&games[0], 17, false, Some(32), Some(16))
            .unwrap();
        assert_eq!(actual.legal, seeded.legal);
        for (&a, &b) in actual.logits.iter().zip(&seeded.logits) {
            if a.is_finite() {
                close(f64::from(a), f64::from(b));
            } else {
                assert_eq!(a, b);
            }
        }
        let actual_noise = client
            .evaluate_search(&games[0], 17, true, Some(32), Some(16))
            .unwrap();
        assert_eq!(actual_noise.legal, noisy.legal);
        for (&a, &b) in actual_noise.logits.iter().zip(&noisy.logits) {
            if a.is_finite() {
                close(f64::from(a), f64::from(b));
            } else {
                assert_eq!(a, b);
            }
        }
        // A subsequent clean request remains clean on the same batched worker.
        assert_eq!(
            client
                .evaluate_search(&games[0], 17, false, Some(32), Some(16))
                .unwrap()
                .legal,
            seeded.legal
        );
        let mut handles = Vec::new();
        for game in [&games[2], &games[3]] {
            let mut client = client.clone();
            let barrier = &barrier;
            handles.push(scope.spawn(move || {
                barrier.wait();
                client.evaluate(game).unwrap()
            }));
        }
        barrier.wait();
        for (handle, expected) in handles.into_iter().zip(&singles[2..4]) {
            let actual = handle.join().unwrap();
            close(actual.value, expected.value);
            assert_eq!(actual.legal, expected.legal);
        }
        drop(client); // Last sender disconnects: worker must exit and join.
        worker.join().unwrap()
    });
    assert_eq!(stats.encoder_max_batch, 2);
    assert_eq!(stats.scorer_max_batch, 2);
    assert_eq!(stats.calls, 5);
    assert_eq!(stats.requests, 8);
    assert_eq!(stats.cache_hits, 4);

    // The bounded pipeline splits four slots into batches of at most two.
    // Duplicate requests must share CPU preparation/encoding within each batch
    // even with the context cache disabled, and all clients must drain on exit.
    let mut evaluator = OnnxEvaluator::load(&model, None, 1, device).unwrap();
    evaluator.configure_features(4, 0).unwrap();
    evaluator.profile_coarse = true;
    let (worker, client) = BatchingWorker::new(
        evaluator,
        BatchingConfig {
            max_batch: 4,
            max_wait: Duration::from_millis(100),
        },
        4,
    )
    .unwrap();
    let barrier = Barrier::new(5);
    let stats = std::thread::scope(|scope| {
        let worker = scope.spawn(|| worker.run());
        let mut handles = Vec::new();
        for _ in 0..4 {
            let mut client = client.clone();
            let barrier = &barrier;
            let game = &games[0];
            handles.push(scope.spawn(move || {
                barrier.wait();
                client.estimate(game).unwrap()
            }));
        }
        drop(client);
        barrier.wait();
        for handle in handles {
            let actual = handle.join().unwrap();
            close(actual.value, singles[0].value);
            close(actual.score, singles[0].score);
            close(actual.score_stdev, singles[0].score_stdev);
        }
        worker.join().unwrap()
    });
    assert_eq!(stats.requests, 4);
    assert_eq!(stats.value_calls, 4);
    assert_eq!(stats.encoder_batches, 2);
    assert_eq!(stats.encoder_positions, 2);
    assert_eq!(stats.coarse_stages.positions, 2);
    assert_eq!(stats.cache_hits, 0);
    assert_eq!(stats.cache_entries, 0);
}
