"""Initial schema with core tables."""

from alembic import op
import sqlalchemy as sa
from geoalchemy2 import Geography

# revision identifiers, used by Alembic.
revision = "202311240001"
down_revision = None
branch_labels = None
depends_on = None

hazard_type_enum = sa.Enum(
    "pothole",
    "speed_breaker",
    "stalled_vehicle",
    "debris",
    "road_damage",
    name="hazardtype",
)

hazard_severity_enum = sa.Enum("low", "medium", "high", name="hazardseverity")

hazard_status_enum = sa.Enum(
    "active",
    "resolved",
    "false_positive",
    name="hazardstatus",
)

feedback_type_enum = sa.Enum(
    "confirm",
    "resolved",
    "false_positive",
    name="feedbacktype",
)


def upgrade() -> None:
    op.execute("CREATE EXTENSION IF NOT EXISTS postgis")

    hazard_type_enum.create(op.get_bind(), checkfirst=True)
    hazard_severity_enum.create(op.get_bind(), checkfirst=True)
    hazard_status_enum.create(op.get_bind(), checkfirst=True)
    feedback_type_enum.create(op.get_bind(), checkfirst=True)

    op.create_table(
        "users",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("email", sa.String(length=255), nullable=False),
        sa.Column("password_hash", sa.String(length=255), nullable=False),
        sa.Column("full_name", sa.String(length=255), nullable=True),
        sa.Column("is_active", sa.Boolean(), nullable=False, server_default=sa.true()),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            nullable=False,
        ),
        sa.UniqueConstraint("email"),
    )

    op.create_table(
        "hazards",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("hazard_type", hazard_type_enum, nullable=False),
        sa.Column("severity", hazard_severity_enum, nullable=False, server_default="medium"),
        sa.Column("location", Geography(geometry_type="POINT", srid=4326), nullable=False),
        sa.Column("latitude", sa.Numeric(10, 8), nullable=False),
        sa.Column("longitude", sa.Numeric(11, 8), nullable=False),
        sa.Column("image_url", sa.String(length=500), nullable=True),
        sa.Column("confidence_score", sa.Numeric(4, 2), nullable=True),
        sa.Column("verification_count", sa.Integer(), nullable=False, server_default="1"),
        sa.Column("status", hazard_status_enum, nullable=False, server_default="active"),
        sa.Column("detected_by", sa.Integer(), sa.ForeignKey("users.id", ondelete="SET NULL")),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            nullable=False,
        ),
        sa.UniqueConstraint("hazard_type", "latitude", "longitude", name="uq_hazard_type_location"),
    )

    op.create_table(
        "alerts",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("hazard_id", sa.Integer(), sa.ForeignKey("hazards.id", ondelete="CASCADE"), nullable=False),
        sa.Column("user_id", sa.Integer(), sa.ForeignKey("users.id", ondelete="CASCADE"), nullable=False),
        sa.Column("distance_meters", sa.Integer(), nullable=False),
        sa.Column(
            "sent_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            nullable=False,
        ),
    )
    op.create_index("ix_alerts_hazard_id", "alerts", ["hazard_id"])
    op.create_index("ix_alerts_user_id", "alerts", ["user_id"])

    op.create_table(
        "hazard_feedback",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("hazard_id", sa.Integer(), sa.ForeignKey("hazards.id", ondelete="CASCADE"), nullable=False),
        sa.Column("user_id", sa.Integer(), sa.ForeignKey("users.id", ondelete="CASCADE"), nullable=False),
        sa.Column("feedback_type", feedback_type_enum, nullable=False),
        sa.Column("comment", sa.Text(), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            nullable=False,
        ),
    )
    op.create_index("ix_feedback_hazard_id", "hazard_feedback", ["hazard_id"])
    op.create_index("ix_feedback_user_id", "hazard_feedback", ["user_id"])


def downgrade() -> None:
    op.drop_index("ix_feedback_user_id", table_name="hazard_feedback")
    op.drop_index("ix_feedback_hazard_id", table_name="hazard_feedback")
    op.drop_table("hazard_feedback")

    op.drop_index("ix_alerts_user_id", table_name="alerts")
    op.drop_index("ix_alerts_hazard_id", table_name="alerts")
    op.drop_table("alerts")

    op.drop_table("hazards")
    op.drop_table("users")

    feedback_type_enum.drop(op.get_bind(), checkfirst=True)
    hazard_status_enum.drop(op.get_bind(), checkfirst=True)
    hazard_severity_enum.drop(op.get_bind(), checkfirst=True)
    hazard_type_enum.drop(op.get_bind(), checkfirst=True)

