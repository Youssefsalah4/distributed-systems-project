| Test | What is tested | Expected | Result |
|---|---|---|---|
| `test_single_export_has_readable_columns_and_correct_values` |  |  | PASS |
| `test_multiple_export_one_row_each` |  |  | PASS |
| `test_missing_optional_values_become_empty_cells` |  |  | PASS |
| `test_special_characters_stay_valid_csv` |  |  | PASS |
| `test_creates_parent_folders_and_returns_path` |  |  | PASS |
| `test_empty_input_writes_header_only` |  |  | PASS |
| `test_schema_is_created_with_expected_tables` |  |  | PASS |
| `test_save_and_get_roundtrip_is_lossless` |  |  | PASS |
| `test_get_missing_returns_none_and_get_many_raises` |  |  | PASS |
| `test_get_many_keeps_requested_order` |  |  | PASS |
| `test_list_filters_and_ordering` |  |  | PASS |
| `test_date_filters_are_since_inclusive_until_exclusive` |  |  | PASS |
| `test_limit_and_offset` |  |  | PASS |
| `test_sql_injection_attempt_is_harmless` |  |  | PASS |
| `test_delete_cascades_to_child_rows` |  |  | PASS |
| `test_nested_and_awkward_values_survive` |  |  | PASS |
| `test_empty_collections_and_unmatched_worker_keys_roundtrip` |  |  | PASS |
| `test_file_database_persists_between_instances` |  |  | PASS |
| `test_failed_save_rolls_back_everything` |  |  | PASS |
| `test_unopenable_path_raises_database_error` |  |  | PASS |
| `test_newer_schema_version_is_refused` |  |  | PASS |
| `test_corrupt_json_in_a_row_is_reported` |  |  | PASS |
| `test_dummy_provider_is_deterministic_and_in_range` |  |  | PASS |
| `test_psutil_provider_reads_real_values` |  |  | PASS |
| `test_snapshot_before_start_is_all_zero_and_matches_contract` |  |  | PASS |
| `test_counters_progress_and_elapsed_with_fake_clock` |  |  | PASS |
| `test_elapsed_is_frozen_after_stop` |  |  | PASS |
| `test_progress_is_clamped_and_zero_total_is_safe` |  |  | PASS |
| `test_invalid_inputs_are_rejected` |  |  | PASS |
| `test_failing_provider_does_not_crash_and_is_reported` |  |  | PASS |
| `test_partially_available_metrics_keep_the_available_part` |  |  | PASS |
| `test_background_thread_collects_samples_and_stops` |  |  | PASS |
| `test_double_start_raises_and_context_manager_stops` |  |  | PASS |
| `test_worker_count_fn_is_polled_and_its_failures_are_tolerated` |  |  | PASS |
| `test_on_update_is_called_and_a_broken_callback_does_not_stop_monitoring` |  |  | PASS |
| `test_monitoring_overhead_is_measured` |  |  | PASS |
| `test_reset_clears_state_but_not_while_running` |  |  | PASS |
| `test_report_without_charts_is_a_valid_pdf` |  |  | PASS |
| `test_report_with_charts_embeds_images` |  |  | PASS |
| `test_content_reflects_the_experiment` |  |  | PASS |
| `test_missing_and_corrupt_charts_do_not_break_the_report` |  |  | PASS |
| `test_resource_summary_is_shown_when_given_and_n_a_when_partial` |  |  | PASS |
| `test_awkward_text_and_empty_result_do_not_break_layout` |  |  | PASS |
| `test_zero_total_time_and_zero_tasks_do_not_divide_by_zero` |  |  | PASS |
| `test_creates_parent_folders_and_failure_is_wrapped` |  |  | PASS |
| `test_uneven_chunks_no_lost_or_double_counted_points[1003-100]` | Dataset size is not divisible by chunk size. | every point counted exactly once (count == n, sum matches). | PASS |
| `test_uneven_chunks_no_lost_or_double_counted_points[999-1000]` | Dataset size is not divisible by chunk size. | every point counted exactly once (count == n, sum matches). | PASS |
| `test_uneven_chunks_no_lost_or_double_counted_points[1001-1000]` | Dataset size is not divisible by chunk size. | every point counted exactly once (count == n, sum matches). | PASS |
| `test_uneven_chunks_no_lost_or_double_counted_points[7-3]` | Dataset size is not divisible by chunk size. | every point counted exactly once (count == n, sum matches). | PASS |
| `test_single_worker` | Run with exactly 1 worker. | correct result, no deadlock. | PASS |
| `test_more_workers_than_chunks` | 8 workers but only 3 chunks. | correct result, idle workers cause no error. | PASS |
| `test_smallest_dataset` | Dataset with a single point. | correct result, no empty-chunk crash. | PASS |
| `test_largest_dataset_1m_points` | 1,000,000 points (largest benchmark size). | exact count and correct sum. | PASS |
| `test_kmeans_edge_cases_match_sequential[multiprocessing-1003-2-100]` | Real K-Means with uneven chunks / 1 worker / workers > chunks / tiny data. | centers identical to Sequential (diff < 1e-9). | PASS |
| `test_kmeans_edge_cases_match_sequential[multiprocessing-500-1-100]` | Real K-Means with uneven chunks / 1 worker / workers > chunks / tiny data. | centers identical to Sequential (diff < 1e-9). | PASS |
| `test_kmeans_edge_cases_match_sequential[multiprocessing-300-8-100]` | Real K-Means with uneven chunks / 1 worker / workers > chunks / tiny data. | centers identical to Sequential (diff < 1e-9). | PASS |
| `test_kmeans_edge_cases_match_sequential[multiprocessing-30-2-1000]` | Real K-Means with uneven chunks / 1 worker / workers > chunks / tiny data. | centers identical to Sequential (diff < 1e-9). | PASS |
| `test_kmeans_edge_cases_match_sequential[dask-1003-2-100]` | Real K-Means with uneven chunks / 1 worker / workers > chunks / tiny data. | centers identical to Sequential (diff < 1e-9). | PASS |
| `test_kmeans_edge_cases_match_sequential[dask-500-1-100]` | Real K-Means with uneven chunks / 1 worker / workers > chunks / tiny data. | centers identical to Sequential (diff < 1e-9). | PASS |
| `test_kmeans_edge_cases_match_sequential[dask-300-8-100]` | Real K-Means with uneven chunks / 1 worker / workers > chunks / tiny data. | centers identical to Sequential (diff < 1e-9). | PASS |
| `test_kmeans_edge_cases_match_sequential[dask-30-2-1000]` | Real K-Means with uneven chunks / 1 worker / workers > chunks / tiny data. | centers identical to Sequential (diff < 1e-9). | PASS |
| `test_worker_killed_midrun_is_detected` | Kill one Dask worker process during a run and detect the failure. | kill and detection events logged, worker count drops 4 -> 3. | PASS |
| `test_unfinished_tasks_rescheduled_on_survivors` | Tasks that were running on the dead worker are re-run elsewhere. | every in-flight task is 'recovered' on a surviving worker; none finishes on the dead worker after the kill. | PASS |
| `test_accuracy_after_failure_no_lost_or_duplicated_work` | Result after a worker failure equals the no-failure result. | same total and same point count (nothing lost, nothing double-counted). | PASS |
| `test_timeline_has_one_entry_per_task_plus_failed_markers` | Per-task timeline for the Worker Timeline chart. | 24 completed/recovered bars + one 'failed' marker per in-flight task, with start <= end. | PASS |
| `test_baseline_without_kill_is_identical` | Control run with no failure. | all 4 workers survive, no recovered tasks, correct total. | PASS |
| `test_single_worker_skips_kill_gracefully` | Fault injection requested with only 1 worker. | no crash, kill skipped, run still completes correctly. | PASS |
| `test_kmeans_all_modes_identical` | K-Means run in all 3 modes with the same seed. | identical centers and iteration count (diff < 1e-9). | PASS |
| `test_kmeans_matches_sklearn` | Manual K-Means vs scikit-learn on well-separated blobs. | Adjusted Rand Index >= 0.95. | PASS |
| `test_graph_degree_matches_networkx[sequential]` | Degree computed in each mode vs NetworkX. | exact match for every node. | PASS |
| `test_graph_degree_matches_networkx[multiprocessing]` | Degree computed in each mode vs NetworkX. | exact match for every node. | PASS |
| `test_graph_degree_matches_networkx[dask]` | Degree computed in each mode vs NetworkX. | exact match for every node. | PASS |
| `test_graph_bfs_matches_networkx[sequential]` | BFS hop distances from node 0 in each mode vs NetworkX. | exact match (unreachable = inf). | PASS |
| `test_graph_bfs_matches_networkx[multiprocessing]` | BFS hop distances from node 0 in each mode vs NetworkX. | exact match (unreachable = inf). | PASS |
| `test_graph_bfs_matches_networkx[dask]` | BFS hop distances from node 0 in each mode vs NetworkX. | exact match (unreachable = inf). | PASS |
| `test_graph_pagerank_matches_networkx[sequential]` | PageRank in each mode vs NetworkX (damping 0.85). | max difference < 1e-6. | PASS |
| `test_graph_pagerank_matches_networkx[multiprocessing]` | PageRank in each mode vs NetworkX (damping 0.85). | max difference < 1e-6. | PASS |
| `test_graph_pagerank_matches_networkx[dask]` | PageRank in each mode vs NetworkX (damping 0.85). | max difference < 1e-6. | PASS |
