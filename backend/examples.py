# ruff: noqa: E501
from backend.schemas import ExamplePreset

EXAMPLES: list[ExamplePreset] = [
    ExamplePreset(
        id="xs",
        label="XS · typo fix",
        title="Fix typo in login page error message",
        description="The error shown for a wrong password says 'Invalid pasword'. Correct the spelling.",
        issue_type="Bug",
        priority="Low",
    ),
    ExamplePreset(
        id="s",
        label="S · small bug",
        title="Date picker shows wrong default month",
        description="When the form opens in December the date picker defaults to January of the same year instead of the current month. Reproduce by opening the booking form after 1 December. Expected: current month is preselected.",
        issue_type="Bug",
        priority="Medium",
    ),
    ExamplePreset(
        id="m",
        label="M · bug with stack trace",
        title="NullPointerException when saving a project with empty owner",
        description='Saving a project without an owner crashes the request and returns HTTP 500.\n\nException in thread "http-nio-8080-exec-4" java.lang.NullPointerException: Cannot invoke "User.getId()" because "owner" is null\n\tat com.acme.project.ProjectService.save(ProjectService.java:88)\n\tat com.acme.project.ProjectController.create(ProjectController.java:41)\n\tat java.base/jdk.internal.reflect.DirectMethodHandleAccessor.invoke(DirectMethodHandleAccessor.java:103)\n\nSteps: open the project form, leave Owner empty, press Save. The service should validate the owner and return a 400 with a readable message.',
        issue_type="Bug",
        priority="High",
    ),
    ExamplePreset(
        id="l",
        label="L · new feature",
        title="Add CSV export for audit log with date and user filters",
        description="Administrators need to export the audit log as CSV for compliance reviews. The export must respect the current date range and user filters, stream large files without loading everything in memory, and include a header row.\n\nProposed API:\n```\nGET /api/audit/export?from=2026-01-01&to=2026-03-31&user=42\n```\n\nDesign notes are in https://wiki.example.com/audit-export. Add permission checks, unit tests and update the admin documentation.",
        issue_type="Feature",
        priority="Medium",
    ),
    ExamplePreset(
        id="xl",
        label="XL · large refactor",
        title="Migrate the billing module from the legacy ORM to the new data layer",
        description="The billing module still uses the legacy ORM with hand-written SQL in more than forty places. Migrate all entities, repositories and transactions to the new data layer, keep the public service interfaces unchanged, and provide a data migration script for existing invoices. The work touches invoices, payments, refunds, tax rules and reporting jobs, requires a staged rollout behind a feature flag, and needs regression tests for every billing scenario before the legacy code can be removed.",
        issue_type="Improvement",
        priority="High",
    ),
]
