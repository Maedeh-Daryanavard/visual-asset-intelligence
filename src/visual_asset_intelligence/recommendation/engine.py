"""Integrated context-aware recommendation engine."""

from time import perf_counter

from visual_asset_intelligence.database.repositories.aesthetic_repository import (
    AestheticRepository,
)
from visual_asset_intelligence.database.repositories.preference_repository import (
    PreferenceRepository,
)
from visual_asset_intelligence.database.session import (
    create_session,
)
from visual_asset_intelligence.recommendation.explanations import (
    explain_ranking,
)
from visual_asset_intelligence.recommendation.personalized_ranking import (
    rerank_personalized,
)
from visual_asset_intelligence.recommendation.policy_ranking import (
    rerank_with_policy,
)
from visual_asset_intelligence.recommendation.profile_resolution import (
    resolve_preference_profile,
)
from visual_asset_intelligence.recommendation.reranking import (
    RankingCandidate,
)
from visual_asset_intelligence.retrieval.hybrid_search import (
    HybridSearchEngine,
)
from visual_asset_intelligence.schemas.recommendation import (
    RecommendationComponents,
    RecommendationContributions,
    RecommendationRequest,
    RecommendationResponse,
    RecommendationResult,
)


class RecommendationEngine:
    """Combine hybrid retrieval and aesthetic-aware ranking."""

    def __init__(
        self,
        hybrid_engine: HybridSearchEngine,
        session_factory=create_session,
    ) -> None:
        self.hybrid_engine = hybrid_engine
        self.session_factory = session_factory

    def recommend(
        self,
        request: RecommendationRequest,
    ) -> RecommendationResponse:
        """Retrieve, enrich, rerank, and explain assets."""

        total_start = perf_counter()
        personalization_active = request.weights.preference > 0

        profile = None

        attribute_scores = {}

        # 1. Hybrid candidate retrieval

        retrieval_start = perf_counter()

        retrieval_response = self.hybrid_engine.search(request.retrieval)

        retrieval_latency_ms = (perf_counter() - retrieval_start) * 1000

        # 2. Batch aesthetic metadata retrieval

        metadata_start = perf_counter()
        if request.preference_profile is not None:
            profile = request.preference_profile

        elif request.preference_profile_id is not None:
            with self.session_factory() as session:
                profile = resolve_preference_profile(
                    request,
                    PreferenceRepository(session),
                )

        candidates = []
        prediction_metadata = {}

        if retrieval_response.results:
            asset_ids = [item.asset_id for item in retrieval_response.results]

            with self.session_factory() as session:
                repository = AestheticRepository(session)

                if personalization_active:
                    records = repository.get_latest_batch(
                        asset_ids,
                        request.aesthetic_model_name,
                        request.aesthetic_model_version,
                        include_attributes=True,
                    )

                else:
                    records = repository.get_latest_batch(
                        asset_ids,
                        request.aesthetic_model_name,
                        request.aesthetic_model_version,
                    )

                for rank, item in enumerate(
                    retrieval_response.results,
                    start=1,
                ):
                    record = records.get(item.asset_id)
                    if personalization_active and record is not None:
                        attribute_scores[item.asset_id] = {
                            attribute.attribute_name: attribute.score
                            for attribute in record.attributes
                        }

                    if record is not None:
                        prediction_metadata[item.asset_id] = (
                            record.model_name,
                            record.model_version,
                        )

                    candidates.append(
                        RankingCandidate(
                            asset_id=item.asset_id,
                            filename=item.filename,
                            retrieval_rank=rank,
                            fusion_score=item.fusion_score,
                            overall_score=(
                                record.overall_score if record is not None else None
                            ),
                            scene_label=(
                                record.scene_label if record is not None else None
                            ),
                            scene_confidence=(
                                record.scene_confidence if record is not None else None
                            ),
                        )
                    )

        metadata_latency_ms = (perf_counter() - metadata_start) * 1000

        # 3. Context-aware reranking

        reranking_start = perf_counter()
        if personalization_active:
            if profile is None:
                raise RuntimeError("Personalization requires a resolved profile.")

            personalized = rerank_personalized(
                candidates,
                attribute_scores=attribute_scores,
                profile=profile,
                request=request,
                rrf_k=retrieval_response.rrf_k,
            )

            results = []

            for rank, item in enumerate(
                personalized.results,
                start=1,
            ):
                candidate = item.candidate

                metadata = prediction_metadata.get(candidate.asset_id)

                rank_change = candidate.retrieval_rank - rank

                results.append(
                    RecommendationResult(
                        asset_id=candidate.asset_id,
                        filename=candidate.filename,
                        rank=rank,
                        retrieval_rank=candidate.retrieval_rank,
                        retrieval_fusion_score=candidate.fusion_score,
                        aesthetic_prediction_available=(metadata is not None),
                        overall_aesthetic_score=(candidate.overall_score),
                        scene_label=candidate.scene_label,
                        scene_confidence=candidate.scene_confidence,
                        aesthetic_model_name=(
                            metadata[0] if metadata is not None else None
                        ),
                        aesthetic_model_version=(
                            metadata[1] if metadata is not None else None
                        ),
                        components=item.components,
                        effective_weights=item.effective_weights,
                        contributions=item.contributions,
                        recommendation_score=item.final_score,
                        preference_match=item.preference_match,
                        explanation=[
                            *item.reasons,
                            f"Rank change: {rank_change:+d}.",
                        ],
                    )
                )

            reranking_latency_ms = (perf_counter() - reranking_start) * 1000

            candidate_count = len(candidates)

            with_predictions = len(prediction_metadata)

            return RecommendationResponse(
                query_asset_id=retrieval_response.query_asset_id,
                query=retrieval_response.query,
                target_scene=request.target_scene,
                context_matching_mode=request.context_matching_mode,
                requested_weights=request.weights,
                preference_profile_id=request.preference_profile_id,
                preference_profile_name=profile.name,
                preference_missing_policy=request.preference_missing_policy,
                personalization_active=True,
                aesthetic_model_name=request.aesthetic_model_name,
                aesthetic_model_version=request.aesthetic_model_version,
                missing_prediction_policy=request.missing_prediction_policy,
                candidate_count=candidate_count,
                candidates_with_predictions=with_predictions,
                candidates_without_predictions=(candidate_count - with_predictions),
                excluded_candidates=personalized.excluded_count,
                count=len(results),
                results=results,
                retrieval_latency_ms=retrieval_latency_ms,
                metadata_latency_ms=metadata_latency_ms,
                reranking_latency_ms=reranking_latency_ms,
                total_latency_ms=(perf_counter() - total_start) * 1000,
            )

        ranking = rerank_with_policy(
            candidates,
            weights=request.weights,
            top_k=request.top_k,
            rrf_k=retrieval_response.rrf_k,
            target_scene=request.target_scene,
            context_matching_mode=request.context_matching_mode,
            policy=request.missing_prediction_policy,
        )

        # 4. Structured response and explanations

        results = []

        for rank, outcome in enumerate(
            ranking.results,
            start=1,
        ):
            candidate = outcome.candidate
            ranked = outcome.ranked

            if ranked is None:
                raise RuntimeError("Included candidate has no ranking score.")

            explanation = explain_ranking(
                outcome,
                recommendation_rank=rank,
                target_scene=request.target_scene,
            )

            metadata = prediction_metadata.get(candidate.asset_id)

            results.append(
                RecommendationResult(
                    asset_id=candidate.asset_id,
                    filename=candidate.filename,
                    rank=rank,
                    retrieval_rank=candidate.retrieval_rank,
                    retrieval_fusion_score=candidate.fusion_score,
                    aesthetic_prediction_available=(metadata is not None),
                    overall_aesthetic_score=(candidate.overall_score),
                    scene_label=candidate.scene_label,
                    scene_confidence=candidate.scene_confidence,
                    aesthetic_model_name=(
                        metadata[0] if metadata is not None else None
                    ),
                    aesthetic_model_version=(
                        metadata[1] if metadata is not None else None
                    ),
                    components=RecommendationComponents(
                        retrieval=ranked.retrieval_score,
                        aesthetic=ranked.aesthetic_score,
                        context=ranked.context_score,
                    ),
                    effective_weights=ranked.effective_weights,
                    contributions=RecommendationContributions(
                        retrieval=ranked.retrieval_contribution,
                        aesthetic=ranked.aesthetic_contribution,
                        context=ranked.context_contribution,
                    ),
                    recommendation_score=ranked.final_score,
                    explanation=list(explanation.reasons),
                )
            )

        reranking_latency_ms = (perf_counter() - reranking_start) * 1000

        # 5. Recommendation response

        candidate_count = len(candidates)
        with_predictions = len(prediction_metadata)

        total_latency_ms = (perf_counter() - total_start) * 1000

        return RecommendationResponse(
            query_asset_id=retrieval_response.query_asset_id,
            query=retrieval_response.query,
            target_scene=request.target_scene,
            context_matching_mode=request.context_matching_mode,
            requested_weights=request.weights,
            aesthetic_model_name=request.aesthetic_model_name,
            aesthetic_model_version=request.aesthetic_model_version,
            missing_prediction_policy=(request.missing_prediction_policy),
            candidate_count=candidate_count,
            candidates_with_predictions=with_predictions,
            candidates_without_predictions=(candidate_count - with_predictions),
            excluded_candidates=len(ranking.excluded),
            count=len(results),
            results=results,
            retrieval_latency_ms=retrieval_latency_ms,
            metadata_latency_ms=metadata_latency_ms,
            reranking_latency_ms=reranking_latency_ms,
            total_latency_ms=total_latency_ms,
        )
