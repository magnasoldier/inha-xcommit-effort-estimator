from dataclasses import dataclass

BASE_FILTER = "timespent >= 15m AND timespent <= 80h AND description is not EMPTY"

APACHE_PROJECTS = (
    "HADOOP",
    "HDFS",
    "YARN",
    "MAPREDUCE",
    "HIVE",
    "HBASE",
    "SPARK",
    "KAFKA",
    "CASSANDRA",
    "FLINK",
    "IGNITE",
    "CAMEL",
    "AMBARI",
    "ACCUMULO",
    "DERBY",
    "LUCENE",
    "SOLR",
    "OAK",
    "WICKET",
    "CXF",
    "ARROW",
    "BEAM",
    "CALCITE",
    "DRILL",
    "IMPALA",
    "NIFI",
    "PHOENIX",
    "ZOOKEEPER",
    "TOMEE",
    "JCR",
)

LABELED_FIELDS = (
    "summary,description,issuetype,priority,project,created,resolutiondate,resolution,"
    "status,labels,components,issuelinks,subtasks,worklog"
)
UNLABELED_FIELDS = "summary,description,issuetype"


@dataclass(frozen=True)
class SourceConfig:
    name: str
    base_url: str
    labeled_jql: str
    unlabeled_jql: str
    unlabeled_limit: int


SOURCES: dict[str, SourceConfig] = {
    "mariadb": SourceConfig(
        name="mariadb",
        base_url="https://jira.mariadb.org",
        labeled_jql=f"{BASE_FILTER} AND resolution in (Fixed, Done)",
        unlabeled_jql="resolution in (Fixed, Done) AND description is not EMPTY",
        unlabeled_limit=40000,
    ),
    "atlassian": SourceConfig(
        name="atlassian",
        base_url="https://jira.atlassian.com",
        labeled_jql=f"{BASE_FILTER} AND resolution = Fixed",
        unlabeled_jql="resolution = Fixed AND description is not EMPTY",
        unlabeled_limit=40000,
    ),
    "apache": SourceConfig(
        name="apache",
        base_url="https://issues.apache.org/jira",
        labeled_jql=f"{BASE_FILTER} AND resolution = Fixed AND worklogAuthor not in (githubbot, jira-bot)",
        unlabeled_jql=(
            f"project in ({', '.join(APACHE_PROJECTS)}) AND resolution = Fixed AND description is not EMPTY"
        ),
        unlabeled_limit=80000,
    ),
}
