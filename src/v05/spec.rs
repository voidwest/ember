//! v0.5 experiment specification v1 (`ember.experiment.v1`).
//!
//! The user-authored TOML form is parsed strictly (unknown fields and
//! unknown schema majors fail), defaults are applied explicitly and
//! recorded, and the fully resolved specification is serialized into the
//! bundle.

use crate::plan::ExecutionMode;
use crate::v05::capture::{CaptureSpec, LayerSelector};
use crate::v05::intervention::{InterventionSource, InterventionSpec};
use crate::v05::token_select::TokenSelector;
use serde::{Deserialize, Serialize};
use std::path::PathBuf;

/// Experiment specification schema version identifier.
pub const EXPERIMENT_SCHEMA_V1: &str = "ember.experiment.v1";

/// Field-path error carrying the exact spec location.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpecError {
    /// TOML field path, e.g. `captures[0].tokens.text`.
    pub path: String,
    pub message: String,
}

impl SpecError {
    pub fn at(path: impl Into<String>, message: impl Into<String>) -> SpecError {
        SpecError {
            path: path.into(),
            message: message.into(),
        }
    }
}

impl std::fmt::Display for SpecError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(formatter, "{}: {}", self.path, self.message)
    }
}

impl std::error::Error for SpecError {}

/// One recorded default applied during resolution.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DefaultRecord {
    /// Field path the default applies to.
    pub field: String,
    /// The default value as serialized.
    pub value: String,
}

/// Experiment metadata.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ExperimentMetadata {
    pub name: String,
    #[serde(default)]
    pub description: String,
    /// Sampling seed; 0 means "no stochastic sampling requested".
    #[serde(default)]
    pub seed: u64,
}

/// Model specification.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModelSpec {
    /// Path to the GGUF model file.
    pub path: PathBuf,
    /// Expected model SHA-256 (hex); verified at load when present.
    #[serde(default)]
    pub expected_sha256: String,
    /// Path to `tokenizer.json`; resolved from the architecture when
    /// omitted.
    pub tokenizer: Option<PathBuf>,
    /// Expected tokenizer SHA-256 (hex).
    #[serde(default)]
    pub tokenizer_expected_sha256: String,
    /// Architecture override (`auto`, `gpt2`, `llama`, `qwen3`, `gemma4`);
    /// defaults to `auto`.
    #[serde(default = "default_arch")]
    pub arch: String,
}

/// Resolve one optional spec field: record its default (as the display
/// string given by `record`) when the field is absent and return the value.
/// Validate one id list: every id must be a safe path identifier, must be
/// unique within the list, and must not collide with `other` (intervention
/// ids vs capture ids).
fn validate_unique_ids(kind: &str, ids: &[&str], other: &[&str]) -> Result<(), SpecError> {
    for (index, id) in ids.iter().enumerate() {
        if !is_safe_id(id) {
            return Err(SpecError::at(
                format!("{kind}s[{index}].id"),
                format!("{kind} id {id:?} is not a safe identifier"),
            ));
        }
        if ids[..index].iter().any(|prior| prior == id) {
            return Err(SpecError::at(
                format!("{kind}s[{index}].id"),
                format!("duplicate {kind} id {id:?}"),
            ));
        }
        if other.iter().any(|other_id| other_id == id) {
            return Err(SpecError::at(
                format!("{kind}s[{index}].id"),
                format!("{kind} id {id:?} collides with a capture id"),
            ));
        }
    }
    Ok(())
}

fn take_default<T: Clone>(
    opt: Option<T>,
    field: &str,
    default: T,
    record: impl Into<String>,
    defaults: &mut Vec<DefaultRecord>,
) -> T {
    if opt.is_none() {
        defaults.push(DefaultRecord {
            field: field.into(),
            value: record.into(),
        });
    }
    opt.unwrap_or(default)
}

fn default_arch() -> String {
    "auto".to_string()
}

/// Execution specification.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ExecutionSpec {
    /// `reference` | `planned` | `planned-fused` (default `reference`).
    pub mode: ExecutionMode,
    /// Thread count; 0 resolves to the machine's available parallelism.
    #[serde(default)]
    pub threads: usize,
    /// Deterministic execution (default true): requires greedy sampling
    /// unless an explicit seed is given.
    #[serde(default = "default_true")]
    pub deterministic: bool,
}

fn default_true() -> bool {
    true
}

/// Generation specification.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GenerationSpec {
    #[serde(default)]
    pub max_new_tokens: usize,
    #[serde(default)]
    pub temperature: f32,
}

/// One experiment input.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct InputSpec {
    pub id: String,
    pub text: String,
}

/// Output specification.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OutputSpec {
    /// Bundle output directory (relative to the working directory).
    pub directory: PathBuf,
    /// Tensor payload format; `safetensors` is the only v0.5 format.
    #[serde(default = "default_tensor_format")]
    pub tensor_format: String,
    /// Refuse to overwrite an existing bundle unless true.
    #[serde(default)]
    pub overwrite: bool,
}

fn default_tensor_format() -> String {
    "safetensors".to_string()
}

/// The fully resolved experiment specification (serialized into every
/// bundle as `resolved-experiment.json`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExperimentSpecV1 {
    pub schema: String,
    pub experiment: ExperimentMetadata,
    pub model: ModelSpec,
    pub execution: ExecutionSpec,
    pub generation: GenerationSpec,
    pub inputs: Vec<InputSpec>,
    pub captures: Vec<CaptureSpec>,
    pub interventions: Vec<InterventionSpec>,
    pub output: OutputSpec,
    /// Every default applied during resolution, in field order.
    pub defaults: Vec<DefaultRecord>,
    /// Attribution patching workflow (`crate::v05::attribution`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub attribution: Option<crate::v05::attribution::AttributionSpec>,
    /// Probe bridge workflow (`crate::v05::probe`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub probe: Option<crate::v05::probe::ProbeSpec>,
    /// Feature dictionaries (ADR-0003) that captures and interventions name.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub dictionaries: Vec<crate::v05::dictionary::DictionarySpec>,
}

/// The strict user-authored TOML form: every defaultable field is
/// optional so omitted values are distinguishable from explicit ones.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RawExperimentSpec {
    pub schema: String,
    pub experiment: RawExperimentMetadata,
    pub model: RawModelSpec,
    #[serde(default)]
    pub execution: Option<RawExecutionSpec>,
    #[serde(default)]
    pub generation: Option<RawGenerationSpec>,
    pub inputs: Vec<RawInputSpec>,
    #[serde(default)]
    pub captures: Option<Vec<RawDefinition<CaptureSpec>>>,
    #[serde(default)]
    pub interventions: Option<Vec<RawDefinition<InterventionSpec>>>,
    pub output: RawOutputSpec,
    /// A layer sweep (`crate::v05::sweep`): the spec is then a template
    /// from which one experiment per point is derived, and it does not
    /// resolve as a single experiment.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sweep: Option<crate::v05::sweep::RawSweepSpec>,
    /// Attribution patching (`crate::v05::attribution`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub attribution: Option<RawDefinition<crate::v05::attribution::AttributionSpec>>,
    /// Probe bridge (`crate::v05::probe`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub probe: Option<RawDefinition<crate::v05::probe::ProbeSpec>>,
    /// Feature dictionaries (`crate::v05::dictionary`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dictionaries: Option<Vec<crate::v05::dictionary::DictionarySpec>>,
}

/// A strictly validated definition retaining the fields actually supplied by
/// the author. Keeping the wire value prevents nested Serde defaults from
/// erasing omission provenance before resolution. Serialization retains that
/// omission information as well.
#[derive(Debug, Clone, Serialize)]
#[serde(transparent)]
pub struct RawDefinition<T> {
    value: serde_json::Value,
    #[serde(skip)]
    marker: std::marker::PhantomData<T>,
}

impl<'de, T: serde::de::DeserializeOwned> Deserialize<'de> for RawDefinition<T> {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let mut value = serde_json::Value::deserialize(deserializer)?;
        serde_json::from_value::<T>(value.clone()).map_err(serde::de::Error::custom)?;
        omit_null_fields(&mut value);
        Ok(Self {
            value,
            marker: std::marker::PhantomData,
        })
    }
}

impl<T: Serialize + serde::de::DeserializeOwned> RawDefinition<T> {
    /// Construct a definition for programmatic callers such as the GUI.
    /// Concrete values are explicit; absent optional values remain omitted,
    /// since TOML has no null literal.
    pub fn explicit(value: T) -> Result<Self, serde_json::Error> {
        let mut value = serde_json::to_value(value)?;
        omit_null_fields(&mut value);
        Ok(Self {
            value,
            marker: std::marker::PhantomData,
        })
    }

    fn resolve(self, path: &str, defaults: &mut Vec<DefaultRecord>) -> Result<T, SpecError> {
        let resolved: T = serde_json::from_value(self.value.clone())
            .map_err(|error| SpecError::at(path, error.to_string()))?;
        let mut serialized = serde_json::to_value(&resolved)
            .map_err(|error| SpecError::at(path, error.to_string()))?;
        crate::plan::sort_value_keys(&mut serialized);
        record_nested_defaults(Some(&self.value), &serialized, path, defaults);
        Ok(resolved)
    }
}

fn omit_null_fields(value: &mut serde_json::Value) {
    match value {
        serde_json::Value::Object(fields) => {
            fields.retain(|_, value| !value.is_null());
            for value in fields.values_mut() {
                omit_null_fields(value);
            }
        }
        serde_json::Value::Array(values) => {
            for value in values {
                omit_null_fields(value);
            }
        }
        _ => {}
    }
}

fn record_nested_defaults(
    supplied: Option<&serde_json::Value>,
    resolved: &serde_json::Value,
    path: &str,
    defaults: &mut Vec<DefaultRecord>,
) {
    if let Some(object) = resolved.as_object() {
        for (key, value) in object {
            record_nested_defaults(
                supplied.and_then(|value| value.get(key)),
                value,
                &format!("{path}.{key}"),
                defaults,
            );
        }
    } else if supplied.is_none() {
        defaults.push(DefaultRecord {
            field: path.into(),
            value: resolved
                .as_str()
                .map(str::to_owned)
                .unwrap_or_else(|| resolved.to_string()),
        });
    }
}

fn resolve_definitions<T: Serialize + serde::de::DeserializeOwned>(
    definitions: Option<Vec<RawDefinition<T>>>,
    path: &str,
    defaults: &mut Vec<DefaultRecord>,
) -> Result<Vec<T>, SpecError> {
    let Some(definitions) = definitions else {
        defaults.push(DefaultRecord {
            field: path.into(),
            value: "[]".into(),
        });
        return Ok(Vec::new());
    };
    definitions
        .into_iter()
        .enumerate()
        .map(|(index, definition)| definition.resolve(&format!("{path}[{index}]"), defaults))
        .collect()
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RawExperimentMetadata {
    pub name: String,
    #[serde(default)]
    pub description: Option<String>,
    #[serde(default)]
    pub seed: Option<u64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RawModelSpec {
    pub path: PathBuf,
    #[serde(default)]
    pub expected_sha256: Option<String>,
    #[serde(default)]
    pub tokenizer: Option<PathBuf>,
    #[serde(default)]
    pub tokenizer_expected_sha256: Option<String>,
    #[serde(default)]
    pub arch: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RawExecutionSpec {
    #[serde(default)]
    pub mode: Option<String>,
    #[serde(default)]
    pub threads: Option<usize>,
    #[serde(default)]
    pub deterministic: Option<bool>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RawGenerationSpec {
    #[serde(default)]
    pub max_new_tokens: Option<usize>,
    #[serde(default)]
    pub temperature: Option<f32>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RawInputSpec {
    pub id: String,
    pub text: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RawOutputSpec {
    pub directory: PathBuf,
    #[serde(default)]
    pub tensor_format: Option<String>,
    #[serde(default)]
    pub overwrite: Option<bool>,
}

fn check_schema_version(schema: &str) -> Result<(), SpecError> {
    if schema == EXPERIMENT_SCHEMA_V1 {
        return Ok(());
    }
    // Reject unknown majors; accept only exact v1 (no minor variants
    // exist yet).
    let major_ok = schema
        .strip_prefix("ember.experiment.")
        .map(|version| {
            version
                .strip_prefix("v1")
                .map(|rest| !rest.starts_with(|c: char| c.is_ascii_digit()))
                .unwrap_or(false)
        })
        .unwrap_or(false);
    if major_ok {
        return Err(SpecError::at(
            "schema",
            format!(
                "experiment schema minor version '{schema}' is not supported; \
                 this build supports exactly '{EXPERIMENT_SCHEMA_V1}'"
            ),
        ));
    }
    Err(SpecError::at(
        "schema",
        format!(
            "unsupported experiment schema '{schema}'; this build supports \
             exactly '{EXPERIMENT_SCHEMA_V1}'"
        ),
    ))
}

impl RawExperimentSpec {
    /// Parse a strict TOML document.
    pub fn from_toml_str(text: &str) -> Result<RawExperimentSpec, SpecError> {
        let spec: RawExperimentSpec = toml::from_str(text).map_err(|error| {
            SpecError::at(
                "<toml>",
                format!("malformed experiment specification: {error}"),
            )
        })?;
        Ok(spec)
    }

    /// Validate the schema identifier and resolve all defaults.
    pub fn resolve(self) -> Result<ExperimentSpecV1, SpecError> {
        check_schema_version(&self.schema)?;
        if self.sweep.is_some() {
            return Err(SpecError::at(
                "sweep",
                "this specification declares a [sweep]: it describes one experiment per sweep \
                 point and is run as a sweep (`ember experiment run` handles it), not resolved \
                 as a single experiment",
            ));
        }
        let mut defaults = Vec::new();

        let description = take_default(
            self.experiment.description,
            "experiment.description",
            String::new(),
            "",
            &mut defaults,
        );
        let seed = take_default(
            self.experiment.seed,
            "experiment.seed",
            0,
            "0",
            &mut defaults,
        );
        let expected_sha256 = take_default(
            self.model.expected_sha256,
            "model.expected_sha256",
            String::new(),
            "",
            &mut defaults,
        );
        let tokenizer_expected_sha256 = take_default(
            self.model.tokenizer_expected_sha256,
            "model.tokenizer_expected_sha256",
            String::new(),
            "",
            &mut defaults,
        );
        let arch_default = default_arch();
        let arch = take_default(
            self.model.arch,
            "model.arch",
            arch_default.clone(),
            arch_default,
            &mut defaults,
        );
        if self.model.tokenizer.is_none() {
            defaults.push(DefaultRecord {
                field: "model.tokenizer".into(),
                value: "null (auto)".into(),
            });
        }

        let mode = match self.execution.as_ref().and_then(|e| e.mode.as_deref()) {
            Some(value) => ExecutionMode::from_cli(value)
                .map_err(|error| SpecError::at("execution.mode", error))?,
            None => take_default(
                None,
                "execution.mode",
                ExecutionMode::Reference,
                "reference",
                &mut defaults,
            ),
        };
        let threads = take_default(
            self.execution.as_ref().and_then(|e| e.threads),
            "execution.threads",
            0,
            "0 (auto)",
            &mut defaults,
        );
        let deterministic = take_default(
            self.execution.as_ref().and_then(|e| e.deterministic),
            "execution.deterministic",
            true,
            "true",
            &mut defaults,
        );

        let max_new_tokens = take_default(
            self.generation.as_ref().and_then(|g| g.max_new_tokens),
            "generation.max_new_tokens",
            0,
            "0",
            &mut defaults,
        );
        let temperature = take_default(
            self.generation.as_ref().and_then(|g| g.temperature),
            "generation.temperature",
            0.0,
            "0.0",
            &mut defaults,
        );
        if !temperature.is_finite() {
            return Err(SpecError::at(
                "generation.temperature",
                "temperature must be finite",
            ));
        }
        if temperature < 0.0 {
            return Err(SpecError::at(
                "generation.temperature",
                "temperature must be zero (greedy) or positive",
            ));
        }
        if deterministic && temperature != 0.0 && seed == 0 {
            return Err(SpecError::at(
                "execution.deterministic",
                "deterministic execution requires temperature = 0.0 or an explicit \
                 experiment.seed",
            ));
        }

        let format_default = default_tensor_format();
        let tensor_format = take_default(
            self.output.tensor_format.clone(),
            "output.tensor_format",
            format_default.clone(),
            format_default,
            &mut defaults,
        );
        if tensor_format != "safetensors" {
            return Err(SpecError::at(
                "output.tensor_format",
                format!(
                    "unsupported tensor format '{tensor_format}'; v0.5 supports only \
                     'safetensors'"
                ),
            ));
        }
        let overwrite = take_default(
            self.output.overwrite,
            "output.overwrite",
            false,
            "false",
            &mut defaults,
        );

        if self.inputs.is_empty() {
            return Err(SpecError::at(
                "inputs",
                "the experiment must declare at least one input",
            ));
        }

        let captures = resolve_definitions(self.captures, "captures", &mut defaults)?;
        let interventions =
            resolve_definitions(self.interventions, "interventions", &mut defaults)?;
        let attribution = self
            .attribution
            .map(|definition| definition.resolve("attribution", &mut defaults))
            .transpose()?;
        let probe = self
            .probe
            .map(|definition| definition.resolve("probe", &mut defaults))
            .transpose()?;
        let dictionaries = self.dictionaries.unwrap_or_default();
        let resolved = ExperimentSpecV1 {
            schema: EXPERIMENT_SCHEMA_V1.to_string(),
            experiment: ExperimentMetadata {
                name: self.experiment.name.clone(),
                description,
                seed,
            },
            model: ModelSpec {
                path: self.model.path.clone(),
                expected_sha256,
                tokenizer: self.model.tokenizer.clone(),
                tokenizer_expected_sha256,
                arch,
            },
            execution: ExecutionSpec {
                mode,
                threads,
                deterministic,
            },
            generation: GenerationSpec {
                max_new_tokens,
                temperature,
            },
            inputs: self
                .inputs
                .iter()
                .map(|input| InputSpec {
                    id: input.id.clone(),
                    text: input.text.clone(),
                })
                .collect(),
            captures,
            interventions,
            output: OutputSpec {
                directory: self.output.directory.clone(),
                tensor_format,
                overwrite,
            },
            defaults,
            attribution,
            probe,
            dictionaries,
        };
        resolved.validate()?;
        Ok(resolved)
    }
}

impl ExperimentSpecV1 {
    /// Validate all cross-references and fail-closed rules without model
    /// metadata (contract Gate A).
    pub fn validate(&self) -> Result<(), SpecError> {
        check_schema_version(&self.schema)?;
        if self.experiment.name.trim().is_empty() {
            return Err(SpecError::at(
                "experiment.name",
                "experiment name must not be empty",
            ));
        }
        if !is_safe_id(&self.experiment.name) {
            return Err(SpecError::at(
                "experiment.name",
                format!(
                    "experiment name {:?} contains characters that are unsafe in paths; \
                     use [a-zA-Z0-9._-]",
                    self.experiment.name
                ),
            ));
        }

        let input_ids: Vec<&str> = self.inputs.iter().map(|input| input.id.as_str()).collect();
        let capture_ids: Vec<&str> = self.captures.iter().map(|c| c.id.as_str()).collect();
        let intervention_ids: Vec<&str> =
            self.interventions.iter().map(|i| i.id.as_str()).collect();
        validate_unique_ids("input", &input_ids, &[])?;
        validate_unique_ids("capture", &capture_ids, &[])?;
        validate_unique_ids("intervention", &intervention_ids, &capture_ids)?;

        let input_ids: Vec<String> = input_ids.iter().map(|s| s.to_string()).collect();
        for (index, capture) in self.captures.iter().enumerate() {
            let path = format!("captures[{index}]");
            let selected_inputs = capture
                .inputs
                .resolve(&input_ids)
                .map_err(|message| SpecError::at(format!("{path}.inputs"), message))?;
            if !capture.site.is_per_layer() {
                if !matches!(capture.layers, LayerSelector::All(_)) {
                    return Err(SpecError::at(
                        format!("{path}.layers"),
                        format!(
                            "capture site {} does not carry layers; use layers = \"all\" \
                             (or omit it)",
                            capture.site
                        ),
                    ));
                }
                capture
                    .layers
                    .resolve(1)
                    .map_err(|message| SpecError::at(format!("{path}.layers"), message))?;
            }
            crate::v05::capture::validate_heads(capture.site, capture.heads.as_deref())
                .map_err(|message| SpecError::at(format!("{path}.heads"), message))?;
            if capture.tokens.requires_text() {
                for input in &self.inputs {
                    if selected_inputs.contains(&input.id) && input.text.is_empty() {
                        return Err(SpecError::at(
                            format!("{path}.tokens"),
                            format!(
                                "token selector {:?} requires non-empty input text; input {} \
                                 is empty",
                                capture.tokens, input.id
                            ),
                        ));
                    }
                }
            }
            if let TokenSelector::GeneratedStep { .. } = &capture.tokens
                && self.generation.max_new_tokens == 0
            {
                return Err(SpecError::at(
                    format!("{path}.tokens"),
                    "generated-step token selection requires generation.max_new_tokens > 0",
                ));
            }
        }

        for (index, intervention) in self.interventions.iter().enumerate() {
            let path = format!("interventions[{index}]");
            intervention
                .validate_self()
                .map_err(|message| SpecError::at(path.clone(), message))?;
            let selected_inputs = intervention
                .inputs
                .resolve(&input_ids)
                .map_err(|message| SpecError::at(format!("{path}.inputs"), message))?;
            crate::v05::capture::validate_heads(intervention.site, intervention.heads.as_deref())
                .map_err(|message| SpecError::at(format!("{path}.heads"), message))?;
            if intervention.tokens.requires_text() {
                for input in &self.inputs {
                    if selected_inputs.contains(&input.id) && input.text.is_empty() {
                        return Err(SpecError::at(
                            format!("{path}.tokens"),
                            format!(
                                "token selector {:?} requires non-empty input text; input {} \
                                 is empty",
                                intervention.tokens, input.id
                            ),
                        ));
                    }
                }
            }
            if !intervention.site.is_per_layer() {
                if !matches!(intervention.layers, LayerSelector::All(_)) {
                    return Err(SpecError::at(
                        format!("{path}.layers"),
                        format!(
                            "intervention site {} does not carry layers; use layers = \"all\" \
                             (or omit it)",
                            intervention.site
                        ),
                    ));
                }
                intervention
                    .layers
                    .resolve(1)
                    .map_err(|message| SpecError::at(format!("{path}.layers"), message))?;
            }
            if let Some(InterventionSource::CaptureFromCurrentRun { capture_id }) =
                &intervention.source
                && !capture_ids.iter().any(|known| known == capture_id)
            {
                return Err(SpecError::at(
                    format!("{path}.source"),
                    format!(
                        "source capture id {capture_id:?} does not exist among captures \
                             (known: {capture_ids:?})"
                    ),
                ));
            }
            if let Some(InterventionSource::CaptureFromBundle { bundle_path, .. }) =
                &intervention.source
                && bundle_path.as_os_str().is_empty()
            {
                return Err(SpecError::at(
                    format!("{path}.source"),
                    "source bundle path must not be empty",
                ));
            }
            if let TokenSelector::GeneratedStep { .. } = &intervention.tokens
                && self.generation.max_new_tokens == 0
            {
                return Err(SpecError::at(
                    format!("{path}.tokens"),
                    "generated-step token selection requires generation.max_new_tokens > 0",
                ));
            }
        }

        if let Some(attribution) = &self.attribution {
            let ids: Vec<&str> = self.inputs.iter().map(|input| input.id.as_str()).collect();
            attribution
                .validate(&ids)
                .map_err(|(path, message)| SpecError::at(path, message))?;
            if !self.interventions.is_empty() {
                return Err(SpecError::at(
                    "interventions",
                    "an [attribution] spec runs its own verification patches; declare no \
                     interventions",
                ));
            }
        }
        if let Some(probe) = &self.probe {
            let texts: Vec<&str> = self
                .inputs
                .iter()
                .map(|input| input.text.as_str())
                .collect();
            probe
                .validate(&texts)
                .map_err(|(path, message)| SpecError::at(path, message))?;
            if !self.interventions.is_empty() {
                return Err(SpecError::at(
                    "interventions",
                    "a [probe] spec runs its own interventions along the probe direction; \
                     declare no interventions",
                ));
            }
            if self.attribution.is_some() {
                return Err(SpecError::at(
                    "probe",
                    "declare either [probe] or [attribution], not both",
                ));
            }
        }
        self.validate_dictionaries()?;
        if self.output.directory.as_os_str().is_empty() {
            return Err(SpecError::at(
                "output.directory",
                "output directory must not be empty",
            ));
        }
        Ok(())
    }

    /// Dictionaries (ADR-0003) and the captures and interventions that name
    /// them. Feature indices and the model's width are checked when the
    /// dictionary loads.
    fn validate_dictionaries(&self) -> Result<(), SpecError> {
        use crate::v05::dictionary::{supports_site, MAX_TOP_K};
        let ids: Vec<&str> = self.dictionaries.iter().map(|d| d.id.as_str()).collect();
        validate_unique_ids("dictionary", &ids, &[])?;
        for (index, dictionary) in self.dictionaries.iter().enumerate() {
            let path = format!("dictionaries[{index}]");
            if !is_safe_id(&dictionary.id) {
                return Err(SpecError::at(
                    format!("{path}.id"),
                    "dictionary id must use [a-zA-Z0-9._-] (it names an artifact file)",
                ));
            }
            if dictionary.path.as_os_str().is_empty() {
                return Err(SpecError::at(
                    format!("{path}.path"),
                    "path must not be empty",
                ));
            }
            for (field, hash, file) in [
                ("sha256", &dictionary.sha256, "sae_weights.safetensors"),
                ("config_sha256", &dictionary.config_sha256, "cfg.json"),
            ] {
                if !crate::v05::intervention::is_lower_hex_sha256(hash) {
                    return Err(SpecError::at(
                        format!("{path}.{field}"),
                        format!(
                            "{field} must be the 64 lowercase hex characters of {file}'s SHA-256"
                        ),
                    ));
                }
            }
            if !supports_site(dictionary.site) {
                return Err(SpecError::at(
                    format!("{path}.site"),
                    format!(
                        "a dictionary reads a per-layer site of the model's width; {} is not one",
                        dictionary.site
                    ),
                ));
            }
        }
        // A dictionary is trained at one site and one layer; whatever uses it
        // must name exactly those.
        let dictionary_for = |path: &str,
                              name: &str,
                              site: crate::v05::hook::SemanticHookSite,
                              layers: &LayerSelector,
                              heads: Option<&[usize]>|
         -> Result<(), SpecError> {
            let dictionary = self
                .dictionaries
                .iter()
                .find(|dictionary| dictionary.id == name)
                .ok_or_else(|| {
                    SpecError::at(
                        format!("{path}.dictionary"),
                        format!("no [[dictionaries]] entry has id '{name}'"),
                    )
                })?;
            if site != dictionary.site {
                return Err(SpecError::at(
                    path,
                    format!(
                        "dictionary '{name}' reads {}; this entry is at {site}",
                        dictionary.site
                    ),
                ));
            }
            let only_layer = match layers {
                LayerSelector::List(layers) => layers.as_slice() == [dictionary.layer],
                LayerSelector::Range(range) => {
                    range.start == dictionary.layer && range.end == dictionary.layer + 1
                }
                LayerSelector::All(_) => false,
            };
            if !only_layer {
                return Err(SpecError::at(
                    path,
                    format!(
                        "dictionary '{name}' is trained at layer {0}; set layers = [{0}]",
                        dictionary.layer
                    ),
                ));
            }
            if heads.is_some() {
                return Err(SpecError::at(path, "features and heads cannot be combined"));
            }
            Ok(())
        };
        for (index, capture) in self.captures.iter().enumerate() {
            let Some(features) = &capture.features else {
                continue;
            };
            let path = format!("captures[{index}].features");
            dictionary_for(
                &path,
                &features.dictionary,
                capture.site,
                &capture.layers,
                capture.heads.as_deref(),
            )?;
            if features.top_k == 0 || features.top_k > MAX_TOP_K {
                return Err(SpecError::at(
                    format!("{path}.top_k"),
                    format!("top_k must be between 1 and {MAX_TOP_K}"),
                ));
            }
            if capture.storage == crate::v05::capture::CaptureStorage::SummaryOnly
                || capture.dtype != crate::v05::capture::CaptureDType::F32
            {
                return Err(SpecError::at(
                    path,
                    "a feature capture encodes its stored rows: use storage selected-rows or \
                     full-tensor and dtype f32",
                ));
            }
        }
        for (index, intervention) in self.interventions.iter().enumerate() {
            let Some(features) = &intervention.features else {
                continue;
            };
            let path = format!("interventions[{index}].features");
            dictionary_for(
                &path,
                &features.dictionary,
                intervention.site,
                &intervention.layers,
                intervention.heads.as_deref(),
            )?;
            if features.ids.is_empty() || !features.ids.windows(2).all(|pair| pair[0] < pair[1]) {
                return Err(SpecError::at(
                    format!("{path}.ids"),
                    "feature ids must be non-empty, ascending and without repeats",
                ));
            }
            use crate::v05::intervention::InterventionOperation as Op;
            if matches!(
                intervention.operation,
                Op::Steer { .. } | Op::AblateProjection | Op::RestoreOriginal
            ) {
                return Err(SpecError::at(
                    path,
                    format!(
                        "{} does not act on features; use zero, scale, replace, add-delta or \
                         interpolate",
                        intervention.operation.kind_name()
                    ),
                ));
            }
        }
        Ok(())
    }
}

/// Restrict experiment/input/capture/intervention ids to characters that
/// are safe in paths and bundle identifiers.
pub fn is_safe_id(id: &str) -> bool {
    !id.is_empty()
        && id.len() <= 128
        && id
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_' | b'.'))
}

#[cfg(test)]
mod tests {
    use super::*;

    const VALID_SPEC: &str = r#"
schema = "ember.experiment.v1"
[experiment]
name = "layerwise-target-capture"
description = "capture prompt-final and target-final-subtoken representations."
seed = 42
[model]
path = "/models/model.gguf"
expected_sha256 = "aa"
[execution]
mode = "planned-fused"
threads = 8
deterministic = true
[generation]
max_new_tokens = 0
temperature = 0.0
[[inputs]]
id = "example-001"
text = "some prompt"
[[captures]]
id = "prompt-final"
site = "residual-post-mlp"
layers = "all"
[captures.tokens]
kind = "prompt-final"
[output]
directory = "runs/layerwise-target-capture"
tensor_format = "safetensors"
overwrite = false
"#;

    #[test]
    fn valid_spec_and_default_recording() {
        let resolved = RawExperimentSpec::from_toml_str(VALID_SPEC)
            .unwrap()
            .resolve()
            .unwrap();
        assert_eq!(
            (
                resolved.schema.as_str(),
                resolved.experiment.seed,
                resolved.execution.mode,
                resolved.execution.threads
            ),
            (EXPERIMENT_SCHEMA_V1, 42, ExecutionMode::PlannedFused, 8)
        );
        let fields: Vec<_> = resolved.defaults.iter().map(|r| r.field.as_str()).collect();
        assert_eq!(
            fields,
            [
                "model.tokenizer_expected_sha256",
                "model.arch",
                "model.tokenizer",
                "captures[0].dtype",
                "captures[0].inputs",
                "captures[0].storage",
                "interventions"
            ]
        );

        // Explicit empty collections do not count as defaults
        let expl_empty = RawExperimentSpec::from_toml_str(
            &VALID_SPEC.replace("[experiment]", "interventions = []\n\n[experiment]"),
        )
        .unwrap()
        .resolve()
        .unwrap();
        assert!(!expl_empty
            .defaults
            .iter()
            .any(|r| r.field == "interventions"));

        // Minimal spec records defaults cleanly
        let min = RawExperimentSpec::from_toml_str("schema = \"ember.experiment.v1\"\n[experiment]\nname = \"minimal\"\n[model]\npath = \"m.gguf\"\n[[inputs]]\nid = \"i1\"\ntext = \"hello\"\n[output]\ndirectory = \"runs/minimal\"\n")
            .unwrap()
            .resolve()
            .unwrap();
        assert_eq!(
            (
                min.execution.mode,
                min.execution.threads,
                min.output.tensor_format.as_str()
            ),
            (ExecutionMode::Reference, 0, "safetensors")
        );
        assert!(!min.defaults.is_empty());

        // Nested defaults round-trip and match explicit definitions semantically
        let text = format!(
            "{}\n[[interventions]]\nid = \"zero\"\nsite = \"mlp-output\"\noperation = {{ kind = \"zero\" }}\ntokens = {{ kind = \"prompt-final\" }}\n",
            VALID_SPEC
                .replace("layers = \"all\"", "layers = { start = 0, end = 2 }")
                .replace("kind = \"prompt-final\"", "kind = \"matched-span\"\ntext = \"some\"\noccurrence = 0\nsubtokens = \"all\"")
        );
        let raw = RawExperimentSpec::from_toml_str(&text).unwrap();
        let mut omitted = raw.clone().resolve().unwrap();
        assert_eq!(
            omitted,
            RawExperimentSpec::from_toml_str(&toml::to_string(&raw).unwrap())
                .unwrap()
                .resolve()
                .unwrap()
        );
        let mut explicit = raw;
        explicit.captures = Some(
            omitted
                .captures
                .iter()
                .cloned()
                .map(RawDefinition::explicit)
                .collect::<Result<_, _>>()
                .unwrap(),
        );
        explicit.interventions = Some(
            omitted
                .interventions
                .iter()
                .cloned()
                .map(RawDefinition::explicit)
                .collect::<Result<_, _>>()
                .unwrap(),
        );
        let mut explicit = RawExperimentSpec::from_toml_str(&toml::to_string(&explicit).unwrap())
            .unwrap()
            .resolve()
            .unwrap();
        assert!(!explicit
            .defaults
            .iter()
            .any(|r| r.field.starts_with("captures[0]") || r.field.contains("compatibility")));
        omitted.defaults.clear();
        explicit.defaults.clear();
        assert_eq!(omitted, explicit);
    }

    #[test]
    fn invalid_edits_unknown_and_missing_fields_fail() {
        for (from, to, needle) in [
            (
                "ember.experiment.v1",
                "ember.experiment.v2",
                "unsupported experiment schema",
            ),
            ("ember.experiment.v1", "ember.experiment.v1.1", ""),
            (
                "mode = \"planned-fused\"",
                "mode = \"quantum\"",
                "unknown --execution",
            ),
            (
                "temperature = 0.0",
                "temperature = -0.5",
                "zero (greedy) or positive",
            ),
            ("safetensors", "npy", "tensor format"),
            (
                "name = \"layerwise-target-capture\"",
                "name = \"../evil\"",
                "unsafe in paths",
            ),
            (
                "site = \"residual-post-mlp\"\nlayers = \"all\"",
                "site = \"logits\"\nlayers = [3]",
                "does not carry layers",
            ),
        ] {
            let err = RawExperimentSpec::from_toml_str(&VALID_SPEC.replace(from, to))
                .unwrap()
                .resolve()
                .unwrap_err();
            assert!(err.message.contains(needle), "{to}: {err}");
        }

        // Unknown top-level and nested fields fail
        assert!(RawExperimentSpec::from_toml_str(
            &VALID_SPEC.replace("max_new_tokens = 0", "max_new_tokens = 0\nunknown = 1")
        )
        .is_err());
        assert!(
            serde_json::from_str::<crate::v05::intervention::InterventionOperation>(
                r#"{"kind":"zero","unexpected":true}"#
            )
            .is_err()
        );
        assert!(
            serde_json::from_str::<InterventionSource>(r#"{"kind":"zero","unexpected":true}"#)
                .is_err()
        );

        // Missing required fields cannot be defaulted away
        for path in [
            vec!["schema"],
            vec!["experiment"],
            vec!["model"],
            vec!["inputs"],
            vec!["output"],
            vec!["experiment", "name"],
            vec!["model", "path"],
            vec!["output", "directory"],
        ] {
            let mut val: toml::Value = toml::from_str(VALID_SPEC).unwrap();
            let mut t = &mut val;
            for k in &path[..path.len() - 1] {
                t = t.get_mut(*k).unwrap();
            }
            t.as_table_mut().unwrap().remove(*path.last().unwrap());
            assert!(
                RawExperimentSpec::from_toml_str(&toml::to_string(&val).unwrap()).is_err(),
                "{path:?}"
            );
        }
        for (arr, fields) in [
            ("inputs", &["id", "text"][..]),
            ("captures", &["id", "site", "tokens"][..]),
        ] {
            for f in fields {
                let mut val: toml::Value = toml::from_str(VALID_SPEC).unwrap();
                val[arr][0].as_table_mut().unwrap().remove(*f);
                assert!(RawExperimentSpec::from_toml_str(&toml::to_string(&val).unwrap()).is_err());
            }
        }
    }

    #[test]
    fn tagged_variants_and_text_selectors_strict() {
        fn check<T: serde::de::DeserializeOwned>(cases: &[&str], optional: &[&str]) {
            for text in cases {
                let complete: serde_json::Value = serde_json::from_str(text).unwrap();
                assert!(
                    serde_json::from_value::<T>(complete.clone()).is_ok(),
                    "{text}"
                );
                for key in complete.as_object().unwrap().keys() {
                    if !optional.contains(&key.as_str()) {
                        let mut missing = complete.clone();
                        missing.as_object_mut().unwrap().remove(key);
                        assert!(
                            serde_json::from_value::<T>(missing).is_err(),
                            "{text} missing {key}"
                        );
                    }
                }
            }
        }
        check::<TokenSelector>(
            &[
                r#"{"kind":"prompt-final"}"#,
                r#"{"kind":"absolute-token","index":0}"#,
                r#"{"kind":"relative-token","offset_from_end":0}"#,
                r#"{"kind":"generated-step","step":1}"#,
                r#"{"kind":"matched-span","text":"word","occurrence":1,"subtokens":"final","normalization":"none"}"#,
                r#"{"kind":"byte-span","start":0,"end":4,"subtokens":"all"}"#,
            ],
            &["normalization"],
        );
        check::<crate::v05::intervention::InterventionOperation>(
            &[
                r#"{"kind":"replace"}"#,
                r#"{"kind":"zero"}"#,
                r#"{"kind":"scale","factor":0.5}"#,
                r#"{"kind":"interpolate","alpha":0.5}"#,
                r#"{"kind":"add-delta"}"#,
                r#"{"kind":"restore-original"}"#,
            ],
            &[],
        );
        check::<InterventionSource>(
            &[
                r#"{"kind":"inline-vector","values":[1.0]}"#,
                r#"{"kind":"capture-from-current-run","capture_id":"cap"}"#,
                r#"{"kind":"capture-from-bundle","bundle_path":"source","capture_id":"cap","input_id":"i","layer":0}"#,
                r#"{"kind":"zero"}"#,
            ],
            &[],
        );

        // Text-dependent selectors reject empty text only on targeted inputs
        let mut spec = RawExperimentSpec::from_toml_str(VALID_SPEC)
            .unwrap()
            .resolve()
            .unwrap();
        spec.captures[0].tokens = TokenSelector::ByteSpan {
            start: 0,
            end: 4,
            subtoken_selection: crate::v05::token_select::SubtokenSelection::All,
        };
        spec.inputs.push(InputSpec {
            id: "empty".into(),
            text: String::new(),
        });
        spec.captures[0].inputs =
            crate::v05::capture::InputSelector::List(vec!["example-001".into()]);
        assert!(spec.validate().is_ok());
        spec.captures[0].inputs = crate::v05::capture::InputSelector::All("all".into());
        assert!(spec.validate().is_err());
    }

    #[test]
    fn duplicate_ids_determinism_and_capture_refs() {
        let dup = VALID_SPEC
            .replace("[[captures]]", "[[captures]]\nid = \"dup\"\nsite = \"mlp-output\"\nlayers = \"all\"\n[captures.tokens]\nkind = \"prompt-final\"\n\n[[captures]]")
            .replace("id = \"prompt-final\"\nsite = \"residual-post-mlp\"", "id = \"dup\"\nsite = \"residual-post-mlp\"");
        assert!(RawExperimentSpec::from_toml_str(&dup)
            .unwrap()
            .resolve()
            .unwrap_err()
            .message
            .contains("duplicate capture id"));

        let nondet = VALID_SPEC
            .replace("temperature = 0.0", "temperature = 0.7")
            .replace("seed = 42", "seed = 0");
        assert!(RawExperimentSpec::from_toml_str(&nondet)
            .unwrap()
            .resolve()
            .unwrap_err()
            .message
            .contains("deterministic"));
        assert!(
            RawExperimentSpec::from_toml_str(&nondet.replace("seed = 0", "seed = 7"))
                .unwrap()
                .resolve()
                .is_ok()
        );

        let with_ref = format!("{VALID_SPEC}\n[[interventions]]\nid = \"iv-1\"\nsite = \"residual-post-mlp\"\nlayers = [0]\noperation = {{ kind = \"replace\" }}\nsource = {{ kind = \"capture-from-current-run\", capture_id = \"prompt-final\" }}\n[interventions.tokens]\nkind = \"prompt-final\"\n");
        assert!(RawExperimentSpec::from_toml_str(&with_ref)
            .unwrap()
            .resolve()
            .is_ok());
        assert!(RawExperimentSpec::from_toml_str(
            &with_ref.replace("capture_id = \"prompt-final\"", "capture_id = \"nope\"")
        )
        .unwrap()
        .resolve()
        .is_err());
    }
}
