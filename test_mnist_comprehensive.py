import tensorflow as tf
import numpy as np
from tfviz import TFVizCallback, TFVizConfig
from tfviz.config import Theme, PlotStyle
import matplotlib.pyplot as plt


def create_cnn_model():
    """Create a CNN model for MNIST classification."""
    model = tf.keras.Sequential([
        tf.keras.layers.Conv2D(32, (3, 3), activation='relu', input_shape=(28, 28, 1)),
        tf.keras.layers.MaxPooling2D((2, 2)),
        tf.keras.layers.Conv2D(64, (3, 3), activation='relu'),
        tf.keras.layers.MaxPooling2D((2, 2)),
        tf.keras.layers.Conv2D(64, (3, 3), activation='relu'),
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(64, activation='relu'),
        tf.keras.layers.Dropout(0.5),
        tf.keras.layers.Dense(10, activation='softmax')
    ])
    
    model.compile(
        optimizer='adam',
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    
    return model


def load_mnist_data():
    """Load and preprocess MNIST dataset."""
    print("Loading MNIST dataset...")
    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()
    
    # Normalize pixel values
    x_train = x_train.astype('float32') / 255.0
    x_test = x_test.astype('float32') / 255.0
    
    # Reshape for CNN
    x_train = x_train.reshape(-1, 28, 28, 1)
    x_test = x_test.reshape(-1, 28, 28, 1)
    
    print(f"Training set: {x_train.shape[0]} samples")
    print(f"Test set: {x_test.shape[0]} samples")
    
    return (x_train, y_train), (x_test, y_test)


def test_basic_tfviz():
    """Test basic TFViz functionality with MNIST."""
    print("\n" + "="*50)
    print("TEST 1: Basic TFViz with MNIST")
    print("="*50)
    
    # Load data
    (x_train, y_train), (x_test, y_test) = load_mnist_data()
    
    # Create model
    print("Creating CNN model...")
    model = create_cnn_model()
    
    # Setup TFViz
    print("Setting up TFViz...")
    config = TFVizConfig(
        theme=Theme.LIGHT,
        save_plots=True,
        save_directory="./mnist_basic_plots"
    )
    
    callback = TFVizCallback(
        config=config,
        plot_frequency=2,
        figure_name="mnist_basic"
    )
    
    # Train model
    print("Starting training...")
    history = model.fit(
        x_train, y_train,
        epochs=5,
        batch_size=128,
        validation_data=(x_test, y_test),
        callbacks=[callback],
        verbose=1
    )
    
    # Evaluate
    test_loss, test_accuracy = model.evaluate(x_test, y_test, verbose=0)
    
    print(f"\nResults:")
    print(f"Final Training Loss: {history.history['loss'][-1]:.4f}")
    print(f"Final Training Accuracy: {history.history['accuracy'][-1]:.4f}")
    print(f"Final Validation Loss: {history.history['val_loss'][-1]:.4f}")
    print(f"Final Validation Accuracy: {history.history['val_accuracy'][-1]:.4f}")
    print(f"Test Loss: {test_loss:.4f}")
    print(f"Test Accuracy: {test_accuracy:.4f}")
    
    return model, history, callback


def test_advanced_tfviz():
    """Test advanced TFViz features with MNIST."""
    print("\n" + "="*50)
    print("TEST 2: Advanced TFViz Features")
    print("="*50)
    
    # Load data
    (x_train, y_train), (x_test, y_test) = load_mnist_data()
    
    # Create model
    print("Creating CNN model...")
    model = create_cnn_model()
    
    # Setup advanced TFViz configuration
    print("Setting up advanced TFViz...")
    config = TFVizConfig(
        theme=Theme.DARK,
        save_plots=True,
        save_directory="./mnist_advanced_plots",
        update_config=config.update_config.__class__(
            frequency=1,
            max_points=500,
            async_plotting=True
        )
    )
    
    callback = TFVizCallback(
        config=config,
        plot_frequency=1,
        plot_metrics=['loss', 'accuracy'],
        figure_name="mnist_advanced"
    )
    
    # Add custom metrics during training
    print("Training with custom metrics...")
    for epoch in range(3):
        print(f"\nEpoch {epoch + 1}/3")
        
        # Train one epoch
        history = model.fit(
            x_train, y_train,
            epochs=1,
            batch_size=128,
            validation_data=(x_test, y_test),
            callbacks=[callback],
            verbose=0
        )
        
        # Add custom metrics
        learning_rate = 0.001 * (0.9 ** epoch)
        callback.add_custom_metric("learning_rate", learning_rate, epoch)
        
        # Simulate gradient norm (in real scenario, you'd calculate this)
        gradient_norm = np.random.exponential(1.0)
        callback.add_custom_metric("gradient_norm", gradient_norm, epoch)
        
        print(f"Epoch {epoch + 1} completed")
    
    # Create custom visualizations
    print("Creating custom visualizations...")
    callback.create_custom_figure("learning_analysis", (1, 2))
    callback.plot_to_custom_figure("learning_analysis", "learning_rate", "subplot_0_0")
    callback.plot_to_custom_figure("learning_analysis", "gradient_norm", "subplot_0_1")
    
    # Save all plots
    callback.save_current_plots()
    
    print("Advanced test completed!")
    return callback


def test_custom_visualization():
    """Test custom visualization features."""
    print("\n" + "="*50)
    print("TEST 3: Custom Visualization Features")
    print("="*50)
    
    from tfviz import MetricsTracker, VisualizationEngine
    
    # Create configuration
    config = TFVizConfig(
        theme=Theme.MINIMAL,
        save_plots=True,
        save_directory="./mnist_custom_plots"
    )
    
    # Create components
    metrics_tracker = MetricsTracker(config)
    visualizer = VisualizationEngine(config, metrics_tracker)
    
    print("Simulating training metrics...")
    
    # Simulate realistic training curves
    for epoch in range(15):
        metrics_tracker.update_epoch(epoch)
        
        # Training metrics
        loss = 1.0 - epoch * 0.06 + np.random.normal(0, 0.02)
        accuracy = epoch * 0.08 + np.random.normal(0, 0.01)
        
        # Validation metrics
        val_loss = 1.1 - epoch * 0.05 + np.random.normal(0, 0.03)
        val_accuracy = epoch * 0.07 + np.random.normal(0, 0.015)
        
        # Custom metrics
        learning_rate = 0.001 * (0.95 ** epoch)
        gradient_norm = np.random.exponential(1.0)
        
        metrics_tracker.add_metric("loss", max(0.1, loss))
        metrics_tracker.add_metric("accuracy", min(1.0, accuracy))
        metrics_tracker.add_metric("val_loss", max(0.1, val_loss))
        metrics_tracker.add_metric("val_accuracy", min(1.0, val_accuracy))
        metrics_tracker.add_metric("learning_rate", learning_rate)
        metrics_tracker.add_metric("gradient_norm", gradient_norm)
    
    print("Creating custom figures...")
    
    # Create multiple figures
    visualizer.create_figure("training_curves", (2, 2))
    visualizer.create_figure("learning_metrics", (1, 2))
    
    # Plot specific metrics
    visualizer.plot_metric("training_curves", "loss", "subplot_0_0")
    visualizer.plot_metric("training_curves", "accuracy", "subplot_0_1")
    visualizer.plot_metric("training_curves", "val_loss", "subplot_1_0")
    visualizer.plot_metric("training_curves", "val_accuracy", "subplot_1_1")
    
    # Plot learning metrics
    visualizer.plot_metric("learning_metrics", "learning_rate", "subplot_0_0")
    visualizer.plot_metric("learning_metrics", "gradient_norm", "subplot_0_1")
    
    # Save plots
    visualizer.save_figure("training_curves", "training_curves.png")
    visualizer.save_figure("learning_metrics", "learning_metrics.png")
    
    print("Analyzing metrics...")
    categorized = metrics_tracker.get_metrics_by_category()
    print(f"Categorized metrics: {categorized}")
    
    # Show statistics
    print("\nMetric Statistics:")
    for metric_name in metrics_tracker.get_metric_names():
        stats = metrics_tracker.get_metric_statistics(metric_name)
        print(f"{metric_name}: latest={stats['latest']:.4f}, mean={stats['mean']:.4f}")
    
    print("Custom visualization test completed!")


def test_metrics_analysis():
    """Test metrics analysis capabilities."""
    print("\n" + "="*50)
    print("TEST 4: Metrics Analysis")
    print("="*50)
    
    from tfviz import MetricsTracker
    
    config = TFVizConfig()
    metrics_tracker = MetricsTracker(config)
    
    print("Generating synthetic training data...")
    
    # Generate realistic training curves
    np.random.seed(42)
    for epoch in range(50):
        metrics_tracker.update_epoch(epoch)
        
        # Loss curves (exponential decay)
        loss = 2.0 * np.exp(-epoch / 15) + 0.1 + np.random.normal(0, 0.02)
        val_loss = 2.2 * np.exp(-epoch / 12) + 0.15 + np.random.normal(0, 0.03)
        
        # Accuracy curves (sigmoid-like)
        accuracy = 1.0 - np.exp(-epoch / 8) + np.random.normal(0, 0.01)
        val_accuracy = 0.95 - np.exp(-epoch / 6) + np.random.normal(0, 0.015)
        
        # Learning rate decay
        learning_rate = 0.001 * (0.9 ** epoch)
        
        # Gradient norm (decreasing)
        gradient_norm = 2.0 * np.exp(-epoch / 20) + 0.1 + np.random.exponential(0.1)
        
        metrics_tracker.add_metric("loss", max(0.01, loss))
        metrics_tracker.add_metric("val_loss", max(0.01, val_loss))
        metrics_tracker.add_metric("accuracy", min(1.0, accuracy))
        metrics_tracker.add_metric("val_accuracy", min(1.0, val_accuracy))
        metrics_tracker.add_metric("learning_rate", learning_rate)
        metrics_tracker.add_metric("gradient_norm", gradient_norm)
    
    print("Analyzing metrics...")
    
    # Get categorized metrics
    categorized = metrics_tracker.get_metrics_by_category()
    print(f"\nCategorized Metrics:")
    for category, metrics in categorized.items():
        print(f"  {category}: {metrics}")
    
    # Get statistics for each metric
    print(f"\nDetailed Statistics:")
    for metric_name in metrics_tracker.get_metric_names():
        stats = metrics_tracker.get_metric_statistics(metric_name)
        print(f"  {metric_name}:")
        print(f"    Count: {stats['count']}")
        print(f"    Mean: {stats['mean']:.4f}")
        print(f"    Min: {stats['min']:.4f}")
        print(f"    Max: {stats['max']:.4f}")
        print(f"    Latest: {stats['latest']:.4f}")
    
    # Export/import test
    print(f"\nTesting export/import...")
    exported_data = metrics_tracker.export_metrics()
    print(f"Exported {len(exported_data)} metric types")
    
    # Create new tracker and import data
    new_tracker = MetricsTracker(config)
    new_tracker.import_metrics(exported_data)
    print(f"Imported data successfully")
    
    print("Metrics analysis test completed!")


def main():
    """Run all TFViz tests with MNIST."""
    print("TFViz MNIST Test Suite")
    print("=" * 60)
    
    try:
        # Test 1: Basic functionality
        model, history, callback = test_basic_tfviz()
        
        # Test 2: Advanced features
        advanced_callback = test_advanced_tfviz()
        
        # Test 3: Custom visualization
        test_custom_visualization()
        
        # Test 4: Metrics analysis
        test_metrics_analysis()
        
        print("\n" + "="*60)
        print("ALL TESTS COMPLETED SUCCESSFULLY!")
        print("="*60)
        print("\nGenerated plots:")
        print("- ./mnist_basic_plots/ - Basic TFViz plots")
        print("- ./mnist_advanced_plots/ - Advanced TFViz plots")
        print("- ./mnist_custom_plots/ - Custom visualization plots")
        
        print(f"\nFinal Model Performance:")
        print(f"Test Accuracy: {model.evaluate(x_test, y_test, verbose=0)[1]:.4f}")
        
    except Exception as e:
        print(f"Error during testing: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
