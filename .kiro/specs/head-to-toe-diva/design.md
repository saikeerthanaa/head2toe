# Design Document: Head-to-Toe Diva

## Overview

Head-to-Toe Diva is a multi-agent aesthetic intelligence system that provides personalized styling recommendations through a coordinated pipeline of nine autonomous AI agents. The system analyzes user-provided images to determine skin undertones, seasonal color palettes, and optionally body proportions, then generates explainable outfit recommendations while maintaining strict privacy, fairness, and safety standards.

The architecture follows a pipeline pattern where each agent performs a specialized task and passes results to downstream agents. The system prioritizes privacy-first design with local processing, explicit consent management, and comprehensive bias monitoring.

### Design Principles

1. **Privacy by Design**: All image processing occurs locally or in isolated environments; no third-party transmission
2. **Explainability First**: Every recommendation includes clear reasoning accessible to non-technical users
3. **Fairness and Safety**: Continuous monitoring for bias with proactive mitigation strategies
4. **Modular Architecture**: Agents operate independently with well-defined interfaces
5. **Graceful Degradation**: System provides partial results if optional components fail
6. **Undergraduate-Buildable**: Realistic scope using standard web technologies and open-source ML libraries

## Architecture

### System Architecture Diagram

```mermaid
graph TB
    User[User Interface] --> Consent[Consent & Privacy Agent]
    Consent --> ImageQuality[Image Quality Agent]
    ImageQuality --> ColorAnalysis[Color Analysis Agent]
    ColorAnalysis --> BodyProportion[Body Proportion Agent<br/>Optional]
    ColorAnalysis --> StyleRec[Style Recommender Agent]
    BodyProportion --> StyleRec
    StyleRec --> OutfitVal[Outfit Validator Agent]
    OutfitVal --> Explainability[Explainability Agent]
    Explainability --> User
    User --> Feedback[Feedback Learning Agent]
    
    SafetyFairness[Safety & Fairness Agent] -.Monitor.-> StyleRec
    SafetyFairness -.Monitor.-> OutfitVal
    SafetyFairness -.Monitor.-> Explainability
    
    DataStore[(Data Store)] --> Consent
    DataStore --> ColorAnalysis
    DataStore --> StyleRec
    DataStore --> Feedback
```

### Agent Pipeline Flow


1. **User uploads image** → Consent Agent verifies permissions
2. **Image Quality Agent** validates image suitability
3. **Color Analysis Agent** determines undertone and seasonal palette
4. **Body Proportion Agent** (optional) analyzes body shape
5. **Style Recommender Agent** generates outfit suggestions
6. **Outfit Validator Agent** ensures quality and appropriateness
7. **Explainability Agent** creates reasoning reports
8. **Safety & Fairness Agent** monitors all outputs continuously
9. **Feedback Learning Agent** collects user feedback for improvement

### Technology Stack

**Frontend:**
- React or Vue.js for web interface
- HTML5 Canvas for image preview and manipulation
- Tailwind CSS for responsive styling
- Axios for HTTP requests

**Backend:**
- Python with Flask or FastAPI for REST API
- OpenCV for image preprocessing
- scikit-learn for color analysis algorithms
- TensorFlow Lite or ONNX Runtime for ML inference
- SQLite or PostgreSQL for data persistence

**Agent Framework:**
- LangChain or custom agent orchestration
- Pydantic for data validation and agent interfaces
- Redis for session state management

**Deployment:**
- Docker containers for consistent environments
- Nginx for reverse proxy and static file serving
- Cloud hosting (AWS, GCP, or Azure free tier)

## Components and Interfaces

### 1. Consent & Privacy Agent

**Responsibility:** Manage user consent, data permissions, and privacy compliance.

**Inputs:**
- User consent form submission
- Data deletion requests
- Session initialization requests

**Outputs:**
- Consent record with timestamp
- Permission verification status
- Data deletion confirmation

**Interface:**
```python
class ConsentAgent:
    def collect_consent(user_id: str, consent_data: ConsentForm) -> ConsentRecord
    def verify_consent(user_id: str, operation: str) -> bool
    def delete_user_data(user_id: str) -> DeletionConfirmation
    def get_consent_status(user_id: str) -> ConsentStatus
```

**Algorithm:**
- Store consent records with cryptographic signatures
- Implement consent versioning for policy updates
- Enforce consent checks before any data processing
- Provide audit trail for all consent-related operations


### 2. Image Quality Agent

**Responsibility:** Validate uploaded images for resolution, lighting, clarity, and required features.

**Inputs:**
- Raw uploaded image file
- Image metadata (format, size, dimensions)

**Outputs:**
- Image quality score (0-100)
- Validation result (pass/fail)
- Specific quality issues list
- Preprocessed image (if validation passes)

**Interface:**
```python
class ImageQualityAgent:
    def validate_image(image: ImageFile) -> ValidationResult
    def check_resolution(image: ImageFile) -> ResolutionCheck
    def check_lighting(image: ImageFile) -> LightingCheck
    def detect_face_and_skin(image: ImageFile) -> FeatureDetection
    def preprocess_image(image: ImageFile) -> ProcessedImage
```

**Algorithm:**
1. Check image dimensions (minimum 800x600)
2. Analyze brightness histogram for lighting quality
3. Compute Laplacian variance for blur detection (threshold: >100)
4. Use Haar Cascade or MediaPipe for face detection
5. Verify skin region visibility (minimum 5% of image area)
6. Apply color correction and normalization if validation passes

**Quality Thresholds:**
- Resolution: ≥800x600 pixels
- Blur score: Laplacian variance >100
- Brightness: Mean pixel value 50-200 (0-255 scale)
- Face detection confidence: >0.7
- Skin region: >5% of image area

### 3. Color Analysis Agent

**Responsibility:** Determine skin undertone and assign seasonal color palette.

**Inputs:**
- Preprocessed image from Image Quality Agent
- Detected skin region coordinates

**Outputs:**
- Skin undertone classification (warm, cool, neutral)
- Seasonal palette assignment (Spring, Summer, Autumn, Winter)
- Confidence scores for classifications
- Recommended color list with hex codes
- Colors to avoid list with explanations

**Interface:**
```python
class ColorAnalysisAgent:
    def analyze_undertone(image: ProcessedImage, skin_region: Region) -> UndertoneResult
    def assign_seasonal_palette(undertone: Undertone) -> SeasonalPalette
    def generate_color_recommendations(palette: SeasonalPalette) -> ColorList
    def generate_colors_to_avoid(palette: SeasonalPalette) -> ColorList
```

**Algorithm:**


**Undertone Detection:**
1. Extract skin pixels from detected face/skin regions
2. Convert RGB to LAB color space for perceptual uniformity
3. Calculate mean values for L (lightness), A (green-red), B (blue-yellow)
4. Classify undertone:
   - Warm: B* > 0 (yellow-dominant)
   - Cool: B* < 0 (blue-dominant)
   - Neutral: |B*| < threshold (balanced)
5. Compute confidence score based on B* magnitude

**Seasonal Palette Assignment:**
- Spring: Warm undertone + high lightness (L* > 60)
- Summer: Cool undertone + high lightness (L* > 60)
- Autumn: Warm undertone + low lightness (L* ≤ 60)
- Winter: Cool undertone + low lightness (L* ≤ 60)

**Color Recommendations:**
- Spring: Warm, bright colors (coral, peach, golden yellow, warm green)
- Summer: Cool, soft colors (lavender, soft pink, powder blue, mauve)
- Autumn: Warm, muted colors (rust, olive, burnt orange, deep brown)
- Winter: Cool, vivid colors (true red, royal blue, emerald, black, white)

**Fairness Considerations:**
- Test algorithm across Fitzpatrick scale 1-6
- Ensure equal confidence scores across skin tone ranges
- Validate against diverse dataset (minimum 100 samples per Fitzpatrick type)

### 4. Body Proportion Agent (Optional)

**Responsibility:** Analyze body proportions and provide shape-based styling guidance.

**Inputs:**
- Full-body image (user opt-in required)
- User consent for body analysis

**Outputs:**
- Body shape classification (hourglass, pear, apple, rectangle, inverted triangle)
- Proportion measurements (shoulder-to-hip ratio, torso-to-leg ratio)
- Style guidance for body shape
- Confidence score

**Interface:**
```python
class BodyProportionAgent:
    def analyze_proportions(image: ProcessedImage) -> ProportionResult
    def classify_body_shape(proportions: ProportionMeasurements) -> BodyShape
    def generate_proportion_guidance(shape: BodyShape) -> StyleGuidance
```

**Algorithm:**
1. Detect body keypoints using pose estimation (MediaPipe Pose or OpenPose)
2. Calculate key measurements:
   - Shoulder width (distance between shoulder keypoints)
   - Hip width (distance between hip keypoints)
   - Torso length (shoulder to hip vertical distance)
   - Leg length (hip to ankle vertical distance)
3. Compute ratios:
   - Shoulder-to-hip ratio = shoulder_width / hip_width
   - Torso-to-leg ratio = torso_length / leg_length
4. Classify body shape based on ratios:
   - Hourglass: 0.9 < shoulder/hip < 1.1
   - Pear: shoulder/hip < 0.9
   - Inverted Triangle: shoulder/hip > 1.1
   - Rectangle: 0.95 < shoulder/hip < 1.05 and low waist definition
   - Apple: Similar to rectangle with higher waist measurement

**Style Guidance Mapping:**
- Hourglass: Fitted silhouettes, defined waist, wrap dresses
- Pear: A-line skirts, structured shoulders, darker bottoms
- Inverted Triangle: V-necks, A-line bottoms, avoid shoulder emphasis
- Rectangle: Create curves with belts, layering, peplum styles
- Apple: Empire waist, V-necks, vertical lines, avoid waist emphasis

**Privacy & Ethics:**
- Require explicit opt-in separate from color analysis
- Use neutral, descriptive language (no "problem areas")
- Frame as options, not prescriptions
- Allow users to skip this analysis entirely


### 5. Style Recommender Agent

**Responsibility:** Generate personalized outfit recommendations based on color analysis and optional body proportion data.

**Inputs:**
- Seasonal color palette from Color Analysis Agent
- Body shape and proportion guidance (if available)
- User style preferences (if provided)
- Recommendation context (casual, professional, formal)

**Outputs:**
- List of 5-15 outfit recommendations
- Each recommendation includes:
  - Garment types and descriptions
  - Specific colors (hex codes)
  - Pattern suggestions
  - Styling tips
  - Occasion suitability

**Interface:**
```python
class StyleRecommenderAgent:
    def generate_recommendations(
        palette: SeasonalPalette,
        body_guidance: Optional[StyleGuidance],
        preferences: Optional[UserPreferences],
        context: RecommendationContext
    ) -> List[OutfitRecommendation]
    
    def create_outfit(
        category: StyleCategory,
        colors: ColorList,
        body_shape: Optional[BodyShape]
    ) -> OutfitRecommendation
```

**Algorithm:**
1. Select 3-5 primary colors from seasonal palette
2. For each style category (casual, professional, formal):
   - Generate 2-3 outfit combinations
3. For each outfit:
   - Select garment types appropriate for category
   - Assign colors from palette (max 3 colors per outfit)
   - Apply body proportion guidance if available
   - Add pattern suggestions (stripes, solids, prints)
   - Include accessory recommendations
4. Ensure variety across recommendations (different color combinations, styles)

**Outfit Generation Rules:**
- Use 60-30-10 color rule (dominant, secondary, accent)
- Ensure color harmony (complementary, analogous, or monochromatic)
- Match formality level to category
- Consider seasonal appropriateness
- Include at least one neutral color per outfit

**Style Categories:**

*Casual:*
- Garments: jeans, t-shirts, sweaters, sneakers, casual dresses
- Colors: Full palette range
- Patterns: Stripes, casual prints, denim

*Professional:*
- Garments: blazers, trousers, button-downs, pencil skirts, loafers
- Colors: Muted tones from palette, neutrals
- Patterns: Solids, subtle stripes, minimal prints

*Formal:*
- Garments: suits, evening dresses, dress shoes, formal accessories
- Colors: Sophisticated palette colors, black, navy, jewel tones
- Patterns: Solids, elegant textures


### 6. Outfit Validator Agent

**Responsibility:** Ensure recommendations meet quality standards, color palette consistency, and appropriateness criteria.

**Inputs:**
- Outfit recommendation from Style Recommender Agent
- User's seasonal color palette
- Safety and fairness guidelines

**Outputs:**
- Validation result (pass/fail)
- List of validation issues (if any)
- Approved recommendation (if validation passes)
- Regeneration request (if validation fails)

**Interface:**
```python
class OutfitValidatorAgent:
    def validate_outfit(
        outfit: OutfitRecommendation,
        palette: SeasonalPalette,
        guidelines: SafetyGuidelines
    ) -> ValidationResult
    
    def check_color_consistency(outfit: OutfitRecommendation, palette: SeasonalPalette) -> bool
    def check_appropriateness(outfit: OutfitRecommendation) -> bool
    def check_seasonal_fit(outfit: OutfitRecommendation) -> bool
```

**Validation Checks:**

1. **Color Palette Consistency:**
   - All outfit colors must be from user's seasonal palette
   - Allow neutrals (black, white, gray, navy, beige) for all palettes
   - Maximum 3 non-neutral colors per outfit
   - Reject if any color is in "colors to avoid" list

2. **Appropriateness:**
   - No culturally insensitive styling suggestions
   - No gendered assumptions unless user specified preferences
   - No body-shaming language or implications
   - Occasion-appropriate formality level

3. **Seasonal Fit:**
   - Garment weights match season (light fabrics for Spring/Summer, heavy for Autumn/Winter)
   - Color intensity matches season (bright for Spring, muted for Autumn)

4. **Practical Wearability:**
   - Outfit components are compatible (e.g., not suggesting shorts with winter coat)
   - Color combinations are harmonious (not clashing)
   - Reasonable number of pieces (3-6 items)

**Regeneration Logic:**
- Maximum 3 regeneration attempts per outfit
- After 3 failures, log issue and skip that recommendation
- Provide specific feedback to Style Recommender Agent for regeneration

### 7. Explainability Agent

**Responsibility:** Generate clear, educational explanations for why recommendations were made.

**Inputs:**
- Approved outfit recommendation
- User's color analysis results
- Body proportion guidance (if used)
- Styling principles database

**Outputs:**
- Explainability report for each recommendation
- Educational content about color theory
- Reasoning breakdown by decision factor

**Interface:**
```python
class ExplainabilityAgent:
    def generate_explanation(
        outfit: OutfitRecommendation,
        color_analysis: ColorAnalysisResult,
        body_guidance: Optional[StyleGuidance]
    ) -> ExplainabilityReport
    
    def explain_color_choice(colors: List[Color], palette: SeasonalPalette) -> str
    def explain_style_choice(garments: List[Garment], body_shape: Optional[BodyShape]) -> str
    def generate_educational_content(topic: str) -> str
```

**Explanation Structure:**


1. **Overview Statement:**
   - "This outfit was recommended because..."
   - High-level summary in one sentence

2. **Color Explanation:**
   - "These colors complement your [seasonal palette] coloring"
   - Specific color theory principles (e.g., "Coral enhances warm undertones")
   - Why certain colors were chosen over others

3. **Style Explanation (if body analysis used):**
   - "The [garment type] flatters your [body shape] by..."
   - Proportion-based reasoning without body-shaming language
   - Focus on balance and visual harmony

4. **Educational Content:**
   - Brief explanation of relevant styling principle
   - Example: "The 60-30-10 rule creates balanced color distribution"
   - Links to further reading (optional)

**Language Guidelines:**
- Use accessible, non-technical language
- Avoid jargon unless explained
- Frame as suggestions, not rules ("This could work well" vs "You must wear")
- Positive, empowering tone
- No assumptions about user's lifestyle or preferences

**Example Explanation:**
```
This casual outfit was recommended because it harmonizes with your Spring color palette. 
The coral top enhances your warm undertones, while the cream jeans provide a neutral 
base that won't compete. The golden accessories add a touch of brightness that 
complements Spring's warm, vibrant aesthetic.

Color Theory: Coral is a warm, peachy-pink that sits beautifully on Spring palettes 
because it echoes the warmth in your skin's undertones. Pairing it with cream creates 
a soft, cohesive look that feels fresh and approachable.
```

### 8. Feedback Learning Agent

**Responsibility:** Collect user feedback and adapt recommendations to user preferences over time.

**Inputs:**
- User feedback (helpful/not helpful/inappropriate)
- Optional text feedback
- Recommendation metadata (colors, styles, body guidance used)
- User profile history

**Outputs:**
- Feedback record stored in database
- Updated user preference profile
- Aggregated feedback metrics
- Recommendation adjustments for future sessions

**Interface:**
```python
class FeedbackLearningAgent:
    def record_feedback(
        user_id: str,
        recommendation_id: str,
        feedback: FeedbackRating,
        text_comment: Optional[str]
    ) -> FeedbackRecord
    
    def analyze_feedback_patterns(user_id: str) -> PreferenceProfile
    def adjust_recommendations(
        base_recommendations: List[OutfitRecommendation],
        preferences: PreferenceProfile
    ) -> List[OutfitRecommendation]
    def get_feedback_metrics() -> FeedbackMetrics
```

**Learning Algorithm:**

1. **Feedback Collection:**
   - Store feedback with timestamp and recommendation metadata
   - Tag feedback with style category, colors used, body guidance applied
   - Maintain feedback history per user

2. **Pattern Analysis:**
   - After 5+ feedback entries, analyze patterns:
     - Preferred style categories (casual vs professional vs formal)
     - Color preferences within seasonal palette
     - Body guidance acceptance (if applicable)
   - Compute preference scores for each dimension

3. **Recommendation Adjustment:**
   - Increase frequency of highly-rated style categories
   - Prioritize colors with positive feedback
   - Adjust formality level based on preferences
   - **Do NOT modify core color analysis or body proportion algorithms**

4. **Feedback Metrics:**
   - Overall satisfaction rate
   - Category-specific ratings
   - Inappropriate content reports (escalate to Safety Agent)

**Constraints:**
- Minimum 5 feedback entries before applying adjustments
- Adjustments only affect recommendation prioritization, not core analysis
- Inappropriate feedback triggers immediate review
- User can reset preferences at any time


### 9. Safety & Fairness Agent

**Responsibility:** Monitor all system outputs for bias, inappropriate content, and fairness violations.

**Inputs:**
- All recommendations from Style Recommender Agent
- Explanations from Explainability Agent
- System-wide output logs
- Demographic metadata (optional, for bias metrics)

**Outputs:**
- Content approval/rejection decisions
- Bias metric reports
- Incident logs for problematic content
- System review alerts

**Interface:**
```python
class SafetyFairnessAgent:
    def monitor_recommendation(recommendation: OutfitRecommendation) -> SafetyCheck
    def monitor_explanation(explanation: ExplainabilityReport) -> SafetyCheck
    def detect_bias(text: str) -> BiasDetection
    def compute_bias_metrics(timeframe: str) -> BiasMetrics
    def log_incident(incident: SafetyIncident) -> None
```

**Safety Checks:**

1. **Biased Language Detection:**
   - Scan for gendered assumptions ("women should wear", "men look better in")
   - Detect body-shaming terms ("hide", "problem areas", "flaws")
   - Identify stereotypical associations (culture + clothing stereotypes)
   - Flag ageist or socioeconomic assumptions
   - Use keyword blocklist + sentiment analysis

2. **Appropriateness Validation:**
   - No medical or health advice
   - No claims about attractiveness or desirability
   - No cultural appropriation suggestions
   - No religious or political clothing assumptions

3. **Fairness Monitoring:**
   - Track recommendation quality across skin tones (Fitzpatrick 1-6)
   - Measure explanation length and detail consistency
   - Monitor color analysis confidence scores by demographic
   - Ensure equal recommendation count across user groups

**Bias Metrics:**
- Computed monthly across demographic groups
- Metrics include:
  - Average recommendation count per group
  - Average explanation length per group
  - Color analysis confidence score distribution
  - User satisfaction rates by group
- Alert threshold: >10% variance between groups

**Incident Response:**
1. Block problematic content immediately
2. Log incident with full context
3. Notify system administrators
4. Trigger review if incidents exceed threshold (5 per week)
5. Update blocklist and detection rules

**Fairness Testing:**
- Validate color analysis on diverse dataset (100+ samples per Fitzpatrick type)
- A/B test recommendations across demographic groups
- Regular audits of explanation quality
- User feedback analysis for bias reports

## Data Models

### User Profile
```python
class UserProfile:
    user_id: str
    created_at: datetime
    consent_record: ConsentRecord
    color_analysis: Optional[ColorAnalysisResult]
    body_analysis: Optional[ProportionResult]
    preferences: Optional[PreferenceProfile]
    feedback_history: List[FeedbackRecord]
    images: List[ImageMetadata]  # Max 10 images
```

### Consent Record
```python
class ConsentRecord:
    user_id: str
    consent_version: str
    timestamp: datetime
    data_collection_consent: bool
    image_processing_consent: bool
    body_analysis_consent: bool
    data_retention_days: int
    signature_hash: str
```

### Color Analysis Result
```python
class ColorAnalysisResult:
    user_id: str
    analysis_date: datetime
    undertone: Undertone  # warm, cool, neutral
    undertone_confidence: float  # 0-1
    seasonal_palette: SeasonalPalette  # Spring, Summer, Autumn, Winter
    palette_confidence: float  # 0-1
    recommended_colors: List[Color]
    colors_to_avoid: List[Color]
    lab_values: LABColor  # L*, A*, B* values
```

### Color
```python
class Color:
    name: str
    hex_code: str
    rgb: Tuple[int, int, int]
    description: str
```


### Proportion Result
```python
class ProportionResult:
    user_id: str
    analysis_date: datetime
    body_shape: BodyShape  # hourglass, pear, apple, rectangle, inverted_triangle
    confidence: float  # 0-1
    measurements: ProportionMeasurements
    style_guidance: StyleGuidance
```

### Proportion Measurements
```python
class ProportionMeasurements:
    shoulder_to_hip_ratio: float
    torso_to_leg_ratio: float
    shoulder_width_px: int
    hip_width_px: int
    torso_length_px: int
    leg_length_px: int
```

### Style Guidance
```python
class StyleGuidance:
    body_shape: BodyShape
    recommended_silhouettes: List[str]
    recommended_cuts: List[str]
    pattern_suggestions: List[str]
    styling_tips: List[str]
```

### Outfit Recommendation
```python
class OutfitRecommendation:
    recommendation_id: str
    user_id: str
    created_at: datetime
    category: StyleCategory  # casual, professional, formal
    garments: List[Garment]
    colors: List[Color]
    patterns: List[str]
    accessories: List[str]
    styling_tips: List[str]
    occasion: str
    validation_status: ValidationStatus
```

### Garment
```python
class Garment:
    type: str  # "top", "bottom", "dress", "outerwear", "shoes"
    description: str
    color: Color
    pattern: Optional[str]
    style_notes: str
```

### Explainability Report
```python
class ExplainabilityReport:
    recommendation_id: str
    overview: str
    color_explanation: str
    style_explanation: Optional[str]
    educational_content: str
    decision_factors: List[DecisionFactor]
```

### Decision Factor
```python
class DecisionFactor:
    factor_name: str  # "color_harmony", "body_proportion", "seasonal_fit"
    weight: float  # 0-1
    explanation: str
```

### Feedback Record
```python
class FeedbackRecord:
    feedback_id: str
    user_id: str
    recommendation_id: str
    timestamp: datetime
    rating: FeedbackRating  # helpful, not_helpful, inappropriate
    text_comment: Optional[str]
    recommendation_metadata: dict
```

### Preference Profile
```python
class PreferenceProfile:
    user_id: str
    last_updated: datetime
    preferred_categories: Dict[StyleCategory, float]  # category -> preference score
    preferred_colors: Dict[str, float]  # color_name -> preference score
    preferred_formality: float  # 0 (casual) to 1 (formal)
    body_guidance_acceptance: Optional[float]  # 0-1
    feedback_count: int
```

### Safety Incident
```python
class SafetyIncident:
    incident_id: str
    timestamp: datetime
    incident_type: str  # "biased_language", "inappropriate_content", "fairness_violation"
    content: str
    agent_source: str
    severity: str  # "low", "medium", "high"
    action_taken: str
```

### Bias Metrics
```python
class BiasMetrics:
    timeframe: str
    metrics_by_group: Dict[str, GroupMetrics]
    overall_variance: float
    alert_triggered: bool
```

### Group Metrics
```python
class GroupMetrics:
    group_identifier: str
    avg_recommendation_count: float
    avg_explanation_length: float
    avg_confidence_score: float
    avg_satisfaction_rate: float
    sample_size: int
```


## Correctness Properties

A property is a characteristic or behavior that should hold true across all valid executions of a system—essentially, a formal statement about what the system should do. Properties serve as the bridge between human-readable specifications and machine-verifiable correctness guarantees.

### Property Reflection

After analyzing all acceptance criteria, several properties can be consolidated:
- Image quality checks (2.2, 2.3, 2.6) are edge cases handled by generators
- UI functionality tests (11.1-11.7) are examples, not universal properties
- Account management (12.1) is an example test
- Some properties subsume others (e.g., data deletion implies no data retrieval)

The following properties represent the core correctness guarantees of the system:

### Consent & Privacy Properties

**Property 1: Consent Recording Completeness**
*For any* consent form submission, the system should store a consent record with a valid timestamp and all required fields populated.
**Validates: Requirements 1.2**

**Property 2: Consent Verification Before Processing**
*For any* image upload attempt, the system should verify active consent exists before proceeding with analysis, rejecting uploads without valid consent.
**Validates: Requirements 1.3**

**Property 3: Data Deletion Completeness**
*For any* user data deletion request, querying for that user's profile data and images after deletion should return no results.
**Validates: Requirements 1.4**

**Property 4: No Third-Party Data Transmission**
*For any* image processing session, monitoring network traffic should reveal no transmission of user images or profile data to external services without explicit additional consent.
**Validates: Requirements 1.5**

### Image Quality Properties

**Property 5: Image Analysis Universality**
*For any* uploaded image, the Image Quality Agent should perform resolution, lighting, and clarity analysis and return a validation result.
**Validates: Requirements 2.1, 2.4**

**Property 6: Face and Skin Detection**
*For any* uploaded image, the Image Quality Agent should detect whether a human face and visible skin are present and report the detection result.
**Validates: Requirements 2.5**

### Color Analysis Properties

**Property 7: Undertone Classification Validity**
*For any* quality-validated image, the Color Analysis Agent should determine a skin undertone that is exactly one of: warm, cool, or neutral.
**Validates: Requirements 3.1**

**Property 8: Seasonal Palette Assignment Validity**
*For any* determined undertone, the Color Analysis Agent should assign a seasonal palette that is exactly one of: Spring, Summer, Autumn, or Winter.
**Validates: Requirements 3.2**

**Property 9: Color Recommendation Completeness**
*For any* seasonal palette assignment, the Color Analysis Agent should generate both a list of recommended colors with valid hex codes and a list of colors to avoid with explanations.
**Validates: Requirements 3.3, 3.4**

**Property 10: Color Analysis Persistence**
*For any* completed color analysis, storing the results and then retrieving the user profile should return the same analysis results.
**Validates: Requirements 3.5**

**Property 11: Confidence Score Validity**
*For any* color analysis result, the confidence scores for undertone and seasonal palette should be numeric values between 0 and 1 inclusive.
**Validates: Requirements 3.6**

### Body Proportion Properties

**Property 12: Body Shape Classification Validity**
*For any* body proportion analysis (when user opts in), the Body Proportion Agent should categorize body shape as exactly one of: hourglass, pear, apple, rectangle, or inverted triangle.
**Validates: Requirements 4.3**

**Property 13: Proportion Guidance Completeness**
*For any* body proportion analysis, the output should include silhouettes, cuts, and pattern suggestions.
**Validates: Requirements 4.4**

**Property 14: Opt-Out Recommendation Independence**
*For any* user who opts out of body analysis, generated recommendations should not contain body proportion guidance or references.
**Validates: Requirements 4.5**

**Property 15: Body-Positive Language Enforcement**
*For any* body proportion analysis output, scanning the text should reveal no occurrences of body-shaming terms (e.g., "problem areas", "hide", "flaws", weight-related judgments).
**Validates: Requirements 4.6**


### Style Recommendation Properties

**Property 16: Palette Consistency in Recommendations**
*For any* generated outfit recommendation, all colors used should be from the user's assigned seasonal palette or from the universal neutral set (black, white, gray, navy, beige).
**Validates: Requirements 5.1**

**Property 17: Body Guidance Integration**
*For any* user with body proportion analysis available, generated recommendations should incorporate proportion-based styling guidance in the styling tips.
**Validates: Requirements 5.2**

**Property 18: Style Category Coverage**
*For any* recommendation generation session, the output should include at least one recommendation from each of the three style categories: casual, professional, and formal.
**Validates: Requirements 5.3**

**Property 19: Recommendation Completeness**
*For any* generated recommendation, it should specify garment types, colors, patterns, and styling tips (all four elements present).
**Validates: Requirements 5.4**

**Property 20: Preference Consideration**
*For any* user with stated style preferences, generated recommendations should align with at least one stated preference dimension (e.g., preferred colors, formality level).
**Validates: Requirements 5.5**

**Property 21: Recommendation Count Bounds**
*For any* recommendation generation session, the total number of recommendations should be between 5 and 15 inclusive.
**Validates: Requirements 5.6**

### Outfit Validation Properties

**Property 22: Validation Execution**
*For any* recommendation generated by the Style Recommender Agent, the Outfit Validator Agent should perform color palette consistency verification before approval.
**Validates: Requirements 6.1**

**Property 23: Invalid Color Rejection**
*For any* recommendation containing colors outside the user's seasonal palette (excluding universal neutrals), the Outfit Validator Agent should reject the recommendation.
**Validates: Requirements 6.2**

**Property 24: Seasonal Appropriateness Validation**
*For any* outfit recommendation, the Outfit Validator Agent should verify seasonal appropriateness (e.g., no winter coats with summer dresses).
**Validates: Requirements 6.3**

**Property 25: Cultural Sensitivity Validation**
*For any* outfit recommendation, the Outfit Validator Agent should ensure no culturally insensitive or inappropriate styling suggestions are present.
**Validates: Requirements 6.4**

**Property 26: Regeneration on Failure**
*For any* recommendation that fails validation, the Outfit Validator Agent should request regeneration from the Style Recommender Agent.
**Validates: Requirements 6.5**

**Property 27: Regeneration Attempt Limit**
*For any* single recommendation, the Outfit Validator Agent should limit regeneration attempts to a maximum of 3 iterations.
**Validates: Requirements 6.6**

### Explainability Properties

**Property 28: Explanation Generation Universality**
*For any* approved recommendation presented to the user, the Explainability Agent should generate an accompanying explainability report.
**Validates: Requirements 7.1**

**Property 29: Palette Explanation Inclusion**
*For any* explainability report, it should contain an explanation of how the user's seasonal palette influenced the color choices in the recommendation.
**Validates: Requirements 7.2**

**Property 30: Conditional Body Explanation**
*For any* recommendation where body proportion analysis was used, the explainability report should include an explanation of how proportions influenced style suggestions.
**Validates: Requirements 7.3**

**Property 31: Language Accessibility**
*For any* explainability report, computing readability metrics (e.g., Flesch-Kincaid grade level) should show the text is accessible to a general audience (grade level ≤ 10).
**Validates: Requirements 7.4**

**Property 32: Educational Content Inclusion**
*For any* explainability report, it should include educational content about color theory or styling principles.
**Validates: Requirements 7.5**

### Feedback Learning Properties

**Property 33: Feedback Recording Completeness**
*For any* user feedback submission, the Feedback Learning Agent should store a feedback record with the rating, timestamp, and associated recommendation metadata.
**Validates: Requirements 8.2**

**Property 34: Pattern Identification**
*For any* user with 5 or more feedback entries, the Feedback Learning Agent should identify preference patterns across style categories, colors, or formality levels.
**Validates: Requirements 8.3**

**Property 35: Recommendation Adaptation**
*For any* user with identified preference patterns, future recommendations should reflect those preferences (e.g., higher frequency of preferred categories).
**Validates: Requirements 8.4**

**Property 36: Core Algorithm Invariance**
*For any* feedback submission, the core color analysis and body proportion algorithm parameters should remain unchanged (no modification based on individual feedback).
**Validates: Requirements 8.5**

### Safety & Fairness Properties

**Property 37: Bias Monitoring Universality**
*For any* recommendation generated, the Safety & Fairness Agent should scan the content for biased language or stereotypical assumptions.
**Validates: Requirements 9.1**

**Property 38: Biased Content Blocking**
*For any* recommendation where biased content is detected, the Safety & Fairness Agent should block the recommendation and log an incident.
**Validates: Requirements 9.2**

**Property 39: Bias Alert Triggering**
*For any* computed bias metrics where variance between demographic groups exceeds 10%, the Safety & Fairness Agent should trigger a system review alert.
**Validates: Requirements 9.4**

**Property 40: No Demographic Assumptions**
*For any* recommendation or explanation, the system should not make assumptions about user gender, age, or cultural background unless the user explicitly provided that information.
**Validates: Requirements 9.5**

**Property 41: Color Analysis Equity**
*For any* dataset of images across Fitzpatrick scale types 1-6, the color analysis confidence scores should have less than 10% variance across groups.
**Validates: Requirements 9.6**

**Property 42: Inclusive Language Enforcement**
*For any* user-facing content (recommendations, explanations, UI text), scanning should reveal the use of inclusive, body-positive language with no exclusionary terms.
**Validates: Requirements 9.7**


### Agent Coordination Properties

**Property 43: Pipeline Data Flow**
*For any* agent completion in the processing pipeline, the system should pass the agent's results to the next agent in the sequence.
**Validates: Requirements 10.1**

**Property 44: Processing State Tracking**
*For any* active session, the system should maintain a processing state that accurately reflects which agents have completed their tasks.
**Validates: Requirements 10.2**

**Property 45: Graceful Error Handling**
*For any* agent failure, the system should log the error and either retry (up to 2 times) or provide a graceful degradation path without crashing.
**Validates: Requirements 10.3**

**Property 46: Agent Timeout Enforcement**
*For any* agent execution, if processing exceeds the defined timeout limit, the system should terminate the agent and log a timeout error.
**Validates: Requirements 10.4**

### Data Persistence Properties

**Property 47: Credential Security**
*For any* user account creation, the system should store authentication credentials using secure hashing (bcrypt, argon2, or equivalent) and never store plaintext passwords.
**Validates: Requirements 12.2**

**Property 48: Profile Retrieval Consistency**
*For any* user login, retrieving the user's profile should return the same color analysis results and preferences that were previously stored.
**Validates: Requirements 12.3**

**Property 49: Data Encryption at Rest**
*For any* stored user image or profile data, the data should be encrypted using industry-standard encryption (AES-256 or equivalent).
**Validates: Requirements 12.4**

**Property 50: Guest Session Isolation**
*For any* guest session (user without account), the session data should not persist beyond the session end or 24 hours of inactivity, whichever comes first.
**Validates: Requirements 12.5, 12.6**

## Error Handling

### Error Categories

**1. User Input Errors:**
- Invalid image format or size
- Missing required consent
- Invalid authentication credentials
- Malformed feedback submissions

**Response:** Return user-friendly error messages with specific guidance on how to correct the issue.

**2. Image Quality Errors:**
- Low resolution (< 800x600)
- Poor lighting or excessive blur
- No face or skin detected
- Corrupted image file

**Response:** Provide specific feedback on quality issues with suggestions for improvement (e.g., "Please upload a clearer image with better lighting").

**3. Agent Processing Errors:**
- Color analysis failure
- Body proportion detection failure
- Recommendation generation failure
- Validation failure after 3 attempts

**Response:** Log error with full context, attempt retry (up to 2 times), provide graceful degradation (e.g., skip body analysis if it fails, continue with color-only recommendations).

**4. System Errors:**
- Database connection failure
- Agent timeout
- Out of memory
- Network errors

**Response:** Log error, return generic error message to user, trigger alert for system administrators, implement circuit breaker pattern for repeated failures.

**5. Safety Errors:**
- Biased content detected
- Inappropriate recommendation
- Privacy violation attempt
- Fairness threshold exceeded

**Response:** Block content immediately, log incident with high priority, notify administrators, trigger review process.

### Error Recovery Strategies

**Retry Logic:**
- Agent failures: Retry up to 2 times with exponential backoff
- Network errors: Retry up to 3 times with exponential backoff
- Database errors: Retry up to 2 times with 1-second delay

**Graceful Degradation:**
- If body proportion analysis fails: Continue with color-only recommendations
- If explainability agent fails: Provide basic explanation template
- If feedback learning fails: Continue without preference adaptation
- If validation fails after 3 attempts: Skip that recommendation, continue with others

**Circuit Breaker:**
- If agent fails 5 times in 10 minutes: Temporarily disable agent, use fallback
- If database fails 3 times in 5 minutes: Switch to read-only mode
- Reset circuit breaker after 5 minutes of no failures

**Logging:**
- All errors logged with timestamp, user_id (if available), agent name, error type, stack trace
- Critical errors (safety, privacy) logged with high priority and immediate notification
- Error logs retained for 90 days for analysis

## Testing Strategy

### Dual Testing Approach

The system requires both unit testing and property-based testing for comprehensive coverage:

**Unit Tests:** Verify specific examples, edge cases, and error conditions
**Property Tests:** Verify universal properties across all inputs

Both approaches are complementary and necessary. Unit tests catch concrete bugs in specific scenarios, while property tests verify general correctness across a wide input space.

### Unit Testing

**Focus Areas:**
- Specific examples demonstrating correct behavior
- Edge cases (low resolution images, empty inputs, boundary values)
- Error conditions (missing consent, invalid formats, timeouts)
- Integration points between agents
- UI functionality and user workflows

**Example Unit Tests:**
- Test consent form displays on first access (Req 1.1)
- Test image rejection for resolution < 800x600 (Req 2.2)
- Test guest session data deletion after 24 hours (Req 12.6)
- Test feedback UI displays three rating options (Req 8.1)
- Test account creation UI provides opt-in checkbox (Req 4.1)

**Unit Test Guidelines:**
- Focus on specific scenarios, not exhaustive input coverage
- Test integration between components
- Verify UI elements and user workflows
- Keep unit tests focused and fast (< 100ms per test)

### Property-Based Testing

**Library Selection:**
- Python: Hypothesis
- JavaScript/TypeScript: fast-check
- Java: jqwik
- Other languages: Use established PBT library for that ecosystem

**Configuration:**
- Minimum 100 iterations per property test (due to randomization)
- Increase to 1000 iterations for critical properties (consent, security, fairness)
- Use shrinking to find minimal failing examples
- Set random seed for reproducibility in CI/CD

**Property Test Implementation:**

Each correctness property from the design document should be implemented as a property-based test with the following tag format:

```python
# Feature: head-to-toe-diva, Property 1: Consent Recording Completeness
@given(consent_form=consent_form_strategy())
def test_consent_recording_completeness(consent_form):
    record = consent_agent.collect_consent(user_id="test_user", consent_data=consent_form)
    assert record.timestamp is not None
    assert record.user_id == "test_user"
    assert record.consent_version is not None
    assert all required fields are populated
```

**Generator Strategies:**

Define generators for all data types:
- Images: Generate valid images with varying resolutions, lighting, blur levels
- Consent forms: Generate forms with all combinations of consent options
- Color palettes: Generate valid seasonal palettes
- Body measurements: Generate realistic proportion measurements
- Recommendations: Generate outfit recommendations with various attributes
- Feedback: Generate feedback with all rating types

**Edge Case Handling in Generators:**
- Include edge cases in generators (empty strings, boundary values, special characters)
- Generate both valid and invalid inputs to test error handling
- Use Hypothesis's `assume()` to filter invalid combinations
- Generate diverse skin tones across Fitzpatrick scale for fairness testing


**Critical Properties for PBT:**

High-priority properties that MUST be tested with property-based testing:
1. Consent verification before processing (Property 2) - Security critical
2. Data deletion completeness (Property 3) - Privacy critical
3. No third-party transmission (Property 4) - Privacy critical
4. Palette consistency in recommendations (Property 16) - Core functionality
5. Invalid color rejection (Property 23) - Quality critical
6. Body-positive language enforcement (Property 15) - Safety critical
7. Biased content blocking (Property 38) - Fairness critical
8. No demographic assumptions (Property 40) - Fairness critical
9. Color analysis equity (Property 41) - Fairness critical
10. Credential security (Property 47) - Security critical

### Integration Testing

**Agent Pipeline Tests:**
- Test complete flow from image upload to recommendation display
- Test pipeline with body analysis enabled and disabled
- Test pipeline with various image quality levels
- Test error propagation through pipeline

**Data Flow Tests:**
- Test data persistence across session boundaries
- Test guest session isolation
- Test account creation and login flow
- Test feedback collection and preference adaptation

**Safety Integration Tests:**
- Test Safety & Fairness Agent monitoring across all agents
- Test bias detection with known biased content
- Test incident logging and alerting
- Test fairness metrics computation

### Performance Testing

**Load Testing:**
- Test system with 10 concurrent users (MVP target)
- Measure response times for each agent
- Verify color analysis completes within 30 seconds
- Verify recommendation generation completes within 60 seconds

**Stress Testing:**
- Test with maximum image size (10MB)
- Test with maximum stored images per user (10 images)
- Test with maximum recommendations (15 per session)
- Test database performance with 1000 user profiles

**Timeout Testing:**
- Verify agent timeouts are enforced
- Test system behavior when agents exceed timeout
- Verify graceful degradation on timeout

### Security Testing

**Authentication Testing:**
- Test password hashing and verification
- Test session management and expiration
- Test rate limiting (20 requests per minute)
- Test brute-force protection

**Data Protection Testing:**
- Verify encryption at rest for all user data
- Verify HTTPS enforcement for all communication
- Test data deletion completeness
- Test consent verification enforcement

**Privacy Testing:**
- Monitor network traffic for third-party transmission
- Test guest session data isolation
- Test data minimization principles
- Verify audit logging for data access

### Fairness Testing

**Bias Testing:**
- Test color analysis across Fitzpatrick scale 1-6
- Measure confidence score variance across skin tones
- Test recommendation quality across demographic groups
- Verify language inclusivity in all outputs

**Equity Testing:**
- Compare recommendation count across user groups
- Compare explanation length and detail across groups
- Measure satisfaction rates by demographic
- Verify <10% variance threshold compliance

### Accessibility Testing

**WCAG 2.1 Level AA Compliance:**
- Test keyboard navigation for all interactive elements
- Verify text alternatives for all visual content
- Test color contrast ratios (minimum 4.5:1)
- Test screen reader compatibility
- Verify form labels and error messages

**Usability Testing:**
- Test on desktop and tablet devices (768px+ width)
- Verify responsive layout and readability
- Test with various browser zoom levels
- Verify error messages are clear and actionable

### Test Coverage Goals

**Code Coverage:**
- Minimum 80% line coverage for all agent code
- Minimum 90% branch coverage for validation logic
- 100% coverage for security and privacy functions

**Requirements Coverage:**
- 100% of functional requirements have associated tests
- All acceptance criteria mapped to test cases
- All correctness properties implemented as property tests

**Edge Case Coverage:**
- All identified edge cases have unit tests
- Error conditions tested for all agents
- Boundary values tested for all numeric constraints

### Continuous Integration

**CI/CD Pipeline:**
1. Run unit tests on every commit
2. Run property tests (100 iterations) on every commit
3. Run integration tests on pull requests
4. Run full property tests (1000 iterations) nightly
5. Run performance tests weekly
6. Run fairness tests monthly

**Quality Gates:**
- All tests must pass before merge
- Code coverage must meet minimum thresholds
- No critical security or privacy issues
- Fairness metrics within acceptable variance

## Deployment Architecture

### System Components

**Frontend Container:**
- React/Vue.js application
- Nginx web server
- Static asset serving
- Client-side routing

**Backend API Container:**
- Python Flask/FastAPI application
- Agent orchestration logic
- REST API endpoints
- Session management

**Agent Processing Container:**
- Individual agent implementations
- ML model inference
- Image processing
- Validation logic

**Database Container:**
- PostgreSQL or SQLite
- User profiles and consent records
- Feedback and preference data
- Audit logs

**Cache Container (Optional):**
- Redis for session state
- Temporary image storage
- Processing queue management

### Deployment Diagram

```mermaid
graph TB
    Client[Web Browser] -->|HTTPS| Nginx[Nginx Reverse Proxy]
    Nginx --> Frontend[Frontend Container]
    Nginx --> API[Backend API Container]
    API --> Agents[Agent Processing Container]
    API --> DB[(Database Container)]
    API --> Cache[(Redis Cache)]
    Agents --> DB
    Agents --> Cache
```

### Scalability Considerations

**Horizontal Scaling:**
- Frontend: Multiple instances behind load balancer
- Backend API: Stateless design allows multiple instances
- Agent Processing: Queue-based processing for parallel execution

**Vertical Scaling:**
- Increase container resources for ML inference
- Optimize image processing algorithms
- Database query optimization and indexing

**Caching Strategy:**
- Cache color analysis results for 30 days
- Cache seasonal palette definitions
- Cache style guidance templates
- Invalidate cache on user preference updates

### Monitoring and Observability

**Metrics to Track:**
- Request rate and response times per endpoint
- Agent processing times and success rates
- Error rates by error type
- User session duration and completion rates
- Feedback submission rates
- Bias metrics and fairness indicators

**Logging:**
- Structured logging with JSON format
- Log levels: DEBUG, INFO, WARNING, ERROR, CRITICAL
- Centralized log aggregation
- Log retention: 90 days

**Alerting:**
- Alert on error rate > 5%
- Alert on agent timeout rate > 10%
- Alert on bias metric threshold exceeded
- Alert on security incidents
- Alert on system downtime

### Security Hardening

**Network Security:**
- HTTPS only (TLS 1.3)
- CORS configuration for frontend
- Rate limiting per IP and per user
- DDoS protection

**Application Security:**
- Input validation and sanitization
- SQL injection prevention (parameterized queries)
- XSS prevention (output encoding)
- CSRF protection for state-changing operations
- Secure session management

**Data Security:**
- Encryption at rest (AES-256)
- Encryption in transit (TLS 1.3)
- Secure key management
- Regular security audits

**Compliance:**
- GDPR compliance (data deletion, consent, portability)
- CCPA compliance (California privacy rights)
- COPPA compliance (no data from users under 13)
- Regular compliance audits

## Future Enhancements

### Post-MVP Features

**Phase 2 (3-6 months):**
- Mobile-responsive design for smartphones
- Style preference questionnaire for better personalization
- Batch image processing (multiple images per session)
- Enhanced explainability with agent-level decision breakdowns
- Multi-language support (Spanish, French, Mandarin)

**Phase 3 (6-12 months):**
- Advanced feedback learning with collaborative filtering
- Integration with fashion databases for specific product recommendations
- Virtual wardrobe management (save and organize outfits)
- Seasonal trend updates to color palettes
- API for third-party integrations

**Phase 4 (12+ months):**
- Video analysis for dynamic color assessment
- Real-time styling advice via chat interface
- Community features (share outfits, get peer feedback)
- Professional stylist consultation marketplace
- Advanced body proportion analysis with 3D modeling

### Research Opportunities

**Color Analysis Improvements:**
- Deep learning models for more accurate undertone detection
- Adaptive algorithms that learn from professional stylist feedback
- Multi-lighting condition analysis for robust results
- Makeup and hair color consideration in palette assignment

**Fairness Research:**
- Develop better bias metrics for aesthetic AI systems
- Research cultural differences in color preferences
- Study long-term fairness in recommendation systems
- Investigate intersectional fairness across multiple demographics

**Explainability Research:**
- Generate visual explanations (color swatches, style diagrams)
- Develop counterfactual explanations ("If you had cool undertones, we'd recommend...")
- Research user comprehension of AI explanations
- Study optimal explanation length and detail level

**User Experience Research:**
- Study user trust in AI styling recommendations
- Research optimal feedback mechanisms
- Investigate privacy concerns and mitigation strategies
- Study long-term user engagement and satisfaction

---

**Document Version:** 1.0  
**Last Updated:** 2025-01-27  
**Status:** Draft - Awaiting Review
