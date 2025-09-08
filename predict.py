
import tensorflow as tf

saved_model_path = './imdb_bert'
reloaded_model = tf.saved_model.load(saved_model_path)

examples = [
    'this is such an amazing movie!',
    'The movie was great!',
    'The movie was meh.',
    'The movie was okish.',
    'The movie was terrible...',
]

def print_my_examples(inputs, results):
    for i in range(len(inputs)):
        print(f'input: {inputs[i]:30s} : score: {results[i][0]:.6f}')
    print()

serving_results = reloaded_model.signatures['serving_default'](tf.constant(examples))
serving_results = tf.sigmoid(serving_results['classifier'])
print_my_examples(examples, serving_results)
