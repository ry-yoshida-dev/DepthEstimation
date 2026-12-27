from license_kit import IntendedUse, UsePolicy

COMMERCIAL: UsePolicy = UsePolicy(
    intended_use=IntendedUse(
        is_commercial=True,
        is_research_only=False,
        is_used_for_ai_training=False,
        is_modified=False,
        is_combined=False,
        is_redistributed=False,
        is_offered_over_network=False,
    )
)
